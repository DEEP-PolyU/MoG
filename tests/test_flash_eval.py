from pathlib import Path
import json
import unittest
from tools.flash_eval.compare import compare

from tools.flash_eval.metrics import (SCOPE, answer_metrics, classify_error, count_tokens,
                                     evidence_metrics, evidence_summary, paired_accuracy, scope_summary,
                                     support_change)


def record(answer, label=1):
    return dict(question_id="id", question="Who?", ground_truth="The Cloud",
                generated_answer=answer, correct=label)


class FlashEvaluationTests(unittest.TestCase):
    def test_comparing_runs_preserves_direction_and_rejects_mode_mixture(self):
        first = dict(record("No", 0), dataset="d", model="m", judge_model="m",
                     mode="plain", final_chunk_ids=["a", "b"])
        second = dict(first, correct=1, generated_answer="Cloud", final_chunk_ids=["d", "e"])
        labels = {"d": {"support": {"id": [["a", "d"], ["e"]]}}}
        result = compare([second], [first], labels, iterations=20)
        self.assertEqual(result["delta_pp"], 100)
        self.assertEqual(result["support_per_question"], {"added": 1, "lost": 0, "net": 1})
        with self.assertRaises(ValueError):
            compare([second], [dict(first, mode="ircot5")])

    def test_answer_metrics_keep_entire_output_and_stored_judgment(self):
        result = answer_metrics(record("Cloud, a team!", 0))
        self.assertEqual((result["acc"], result["match"], result["em"]), (0, 1, 0))
        self.assertAlmostEqual(result["f1"], 2 / 3)
        self.assertEqual(answer_metrics(record("CLOUD."))["em"], 1)
        with self.assertRaises(ValueError):
            answer_metrics(record("Cloud", None))

    def test_aliases_and_partial_coverage(self):
        labels = [["a", "alias"], ["b"], ["c"]]
        a = evidence_metrics(["alias", "z"], ["alias", "b", "c", "z"], labels)
        self.assertEqual((a["hits"], a["full"], a["cutoff_loss"]), (1, 0, 1))
        b = evidence_metrics(["d"], ["d"], [["d"]])
        report = evidence_summary([a, b])
        self.assertEqual(report["recall_micro_pct"], 50)
        self.assertAlmostEqual(report["recall_macro_pct"], 200 / 3)
        self.assertEqual(report["hit_pct"], 100)
        self.assertEqual(report["full_pct"], 50)
        self.assertIsNone(report["noise_pct"])
        self.assertEqual(support_change(["a", "c"], ["alias", "b"], labels),
                         dict(added=1, lost=1, net=0))
        with self.assertRaises(ValueError):
            evidence_metrics(["a", "a"], ["a"], labels)

    def test_relevance_and_errors_require_own_labels(self):
        a = evidence_metrics(["x", "z"], ["x", "z"], [["missing"]], relevant={"x": True, "z": False})
        self.assertEqual(a["noise"], .5)
        self.assertEqual(classify_error(0, a), "unresolved")
        self.assertEqual(classify_error(0, a, False), "RE")
        self.assertEqual(classify_error(0, a, True), "CE")
        self.assertEqual(classify_error(0, {"full": 1}), "QAE")
        with self.assertRaises(ValueError):
            evidence_metrics(["x", "z"], ["x", "z"], [["x"]], relevant={"x": True})

    def test_tokens_no_cached_discount_or_judge_in_online_total(self):
        request = dict(stage="sub_answer", ordinal=1, prompt_tokens=100, completion_tokens=5,
                       total_tokens=105, cached_tokens=80)
        a = count_tokens([request, dict(request, ordinal=2), dict(request, stage="judge")])
        self.assertEqual((a["prompt_tokens"], a["online_tokens"], a["judge_tokens"]), (200, 210, 105))
        with self.assertRaises(ValueError):
            count_tokens([request, request])

    def test_one_overrun_is_visible_even_if_mean_is_below_limit(self):
        s = dict(budget_unit="sub_query", first_round_experts=["a"], additional_experts=[],
                 **{k: .1 for k in SCOPE})
        values = scope_summary([s, dict(s, entity_scan_fraction=.45001)])
        self.assertLess(values["entity_scan_fraction_mean_pct"], 45)
        self.assertEqual(values["over_cap_steps"], 1)

    def test_bootstrap_alignment_duplicates_and_missing_data(self):
        a, b = record("Cloud"), dict(record("Rain", 0), question_id="b")
        p = paired_accuracy([a, b], [b, a], iterations=30)
        self.assertEqual((p["delta_pp"], p["ci_low_pp"], p["ci_high_pp"]), (0, 0, 0))
        p = paired_accuracy([a], [dict(a, correct=0)], iterations=30)
        self.assertEqual((p["left_only"], p["delta_pp"], p["ci_low_pp"]), (1, 100, 100))
        for left, right in (([a, a], [a]), ([a], [b]), ([a], [dict(a, ground_truth="Clouds")])):
            with self.assertRaises(ValueError):
                paired_accuracy(left, right)

    def test_archived_mog_results_reproduce_www_table_one_and_three(self):
        root = Path(__file__).resolve().parents[1] / "results/DeepSeek-V3-0324"
        for ds, expected, ircot in (("hotpot", [86.7, 73.6, 51.1, 68.6], 87.8),
                                    ("2wiki", [85.7, 83.2, 62.4, 74.0], 88.4),
                                    ("musique", [66.0, 54.1, 37.4, 54.7], 67.2)):
            for suffix, target in (("", expected), ("_IRCOT-5", [ircot])):
                raw = (root / f"{ds}_MoG{suffix}_results.jsonl").read_bytes().splitlines()
                rows = [r for r in map(json.loads, raw) if "question_id" in r]
                self.assertEqual(len(rows), 1000)
                self.assertEqual(len({r["question_id"] for r in rows}), 1000)
                scores = [answer_metrics(r) for r in rows]
                metrics = ("acc", "match", "em", "f1")[:len(target)]
                self.assertEqual([round(sum(x[k] for x in scores) / 10, 1) for k in metrics], target)
