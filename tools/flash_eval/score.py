"""Score an archived paired Flash run offline. Writes a fresh directory only."""
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean
from collections import defaultdict

from .metrics import (PROTOCOL, answer_metrics, classify_error, count_tokens, evidence_metrics,
                      evidence_summary, paired_accuracy, require, scope_summary)

MODEL = "deepseek-v4.1-flash-1017"


def digest(p):
    return sha256(p.read_bytes()).hexdigest()


def write_csv(path, records):
    fields = list(dict.fromkeys(key for row in records for key in row))
    with path.open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(records)


def load_replay(path):
    if not path:
        return {}
    with path.open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    mapped = {(r["dataset"], r["mode"], r["qid"]): r for r in rows}
    require(len(mapped) == len(rows) > 0, "Empty or duplicate replay")
    return mapped


def evaluate(root, replay, replay_git):
    inputs = {}
    def read(rel):
        data = (root / rel).read_bytes()
        inputs[str(rel)] = sha256(data).hexdigest()
        return json.loads(data)

    config = read("run.json")
    sample = read("sample.json")
    require(config["options"]["model"] == MODEL, "Unexpected generation model")
    require(config["ircot_max"] == 5, "This run adapter expects IRCoT-5")
    require(config["sample_sha256"] == inputs["sample.json"], "Stale sample")
    require(config["git"] == sample["new_git"], "Wrong source revision")
    require(config["final_top_k"] == 20, "Expected original-question Top-20")
    annotations = read("report/support_ids.json")
    selections = load_replay(replay)
    if replay:
        require(replay_git and len(replay_git) == 40, "Supply the replay revision")
    qa, evidence, budgets, detail, pairs = [], [], [], [], []
    for ds, spec in sample["datasets"].items():
        ids = [f"{ds}_{i}" for i in spec["sample"]]
        require(len(set(ids)) == len(ids) == sample["n"], "Duplicate or incomplete sample")
        modes = {}
        for mode, suffix in (("plain", ""), ("ircot5", "_IRCOT-5")):
            pred_path = root / "report" / f"{ds}_MoG{suffix}_results.jsonl"
            inputs[str(pred_path.relative_to(root))] = digest(pred_path)
            predictions = [json.loads(line) for line in pred_path.read_bytes().splitlines() if line.strip()]
            by_id = {r["question_id"]: r for r in predictions}
            require(len(predictions) == len(ids) and set(by_id) == set(ids), "Mismatched prediction IDs")
            modes[mode] = predictions
            label = dict(dataset=ds, mode=mode)
            rows, stages = [], []
            cohorts = defaultdict(list)
            for qid in ids:
                case = read(f"cases/{qid}/{mode}.json")
                r = by_id[qid]
                require(r["model"] == r["judge_model"] == MODEL, "Unexpected generator or judge")
                require((case["dataset"], case["mode"], case["question_id"]) == (ds, mode, qid), "Case mismatch")
                require(all(case[k] == r[k] for k in ("dataset", "mode", "question", "ground_truth",
                            "generated_answer", "correct", "final_chunk_ids")), "Prediction mismatch")
                costs = count_tokens(case["requests"])
                require(all(costs[f] == r[f] for f in ("prompt_tokens", "completion_tokens", "judge_tokens"))
                        and costs["online_tokens"] == r["total_tokens"], "Usage mismatch")
                sub = case["sub_retrieval"]
                extra = case["ircot_retrieval"]
                require(len(sub) == len(case["sub_questions"]) == len(case["sub_answers"]), "Step mismatch")
                require(not extra if mode == "plain" else len(extra) <= 5, "Unexpected IRCoT retrievals")
                steps = sub + extra
                scopes = [s["scope"] for s in steps]
                stages.extend(scopes)
                scope = scope_summary(scopes)
                experts = {e for s in scopes for f in ("first_round_experts", "additional_experts") for e in s[f]}
                orig = dict(**label, question_id=qid, **answer_metrics(case), **costs,
                            subqueries=len(sub), extra=len(extra), distinct_experts=len(experts),
                            budget_violations=scope["over_cap_steps"])
                groups = annotations.get(ds, {}).get("support", {}).get(qid)
                require(groups or ds not in ("hotpot", "2wiki", "musique"),
                        f"Missing evidence annotations for {qid}")
                pool = {c for s in steps for c in s["chunks"]}
                ids_final = case["final_chunk_ids"]
                require(0 < len(ids_final) == len(set(ids_final)) <= 20 and set(ids_final) <= pool,
                        "Invalid final evidence set")
                if groups is not None:
                    live = evidence_metrics(ids_final, pool, groups)
                    cohorts["recorded"].append(live)
                    orig.update(live)
                    orig["error_type"] = classify_error(case["correct"], live)
                if replay:
                    previous = selections.pop((ds, mode, qid))
                    require(previous["v2_ids"].split() == ids_final and previous["source"] == "real",
                            "Replay was generated from different initial evidence")
                    new = previous["v3_ids"].split()
                    if groups is not None:
                        fixed = evidence_metrics(new, pool, groups)
                        require(fixed["hits"] == int(previous["v3_hits"]) and
                                live["hits"] == int(previous["v2_hits"]), "Inconsistent support mapping")
                        cohorts["fixed_replay"].append(fixed)
                        orig.update({"replay_" + k: v for k, v in fixed.items()})
                rows.append(orig)
            detail.extend(rows)
            result = dict(**label, n=len(rows), model=MODEL, source_git=config["git"])
            for m in ("acc", "match", "em", "f1"):
                result[m+"_pct"] = 100 * mean(row[m] for row in rows)
            for m in ("prompt_tokens", "completion_tokens", "online_tokens", "judge_tokens",
                      "decompose_input", "sub_answer_input", "initial_answer_input", "ircot_reason_input",
                      "ircot_answer_input", "subqueries", "extra", "distinct_experts"):
                result[m] = mean(row.get(m, 0) for row in rows)
            qa.append(result)
            for source, records in cohorts.items():
                require(len(records) == len(ids), "Incomplete annotation set")
                evidence.append(dict(**label, source=source,
                                     git=replay_git if source == "fixed_replay" else config["git"],
                                     **evidence_summary(records)))
            budgets.append(dict(**label, **scope_summary(stages)))
        pairs.append(dict(dataset=ds, comparison="ircot5 minus plain",
                          **paired_accuracy(modes["ircot5"], modes["plain"])))
    require(not selections, "Unused replay records")
    meta = dict(protocol=PROTOCOL, source_sha256=inputs, source_git=config["git"],
                temperature=config["options"].get("temperature"),
                thinking=config["options"].get("extra_body", {}).get("thinking", {}).get("type"),
                top_k=config["top_k"], final_top_k=config["final_top_k"], ircot_max=config["ircot_max"],
                data_revision=sample.get("hf_revision"),
                model=MODEL, sample_seed=sample.get("seed"), sample_size_per_dataset=sample["n"],
                sample_sha256=inputs["sample.json"], replay_git=replay_git,
                replay_sha256=digest(replay) if replay else None,
                scorer_sha256={f: digest(Path(__file__).with_name(f)) for f in ("metrics.py", "score.py")})
    return meta, {"qa": qa, "evidence": evidence, "budgets": budgets, "per_question": detail,
                  "paired_ircot": pairs}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--run", required=True, type=Path)
    cli.add_argument("--out", required=True, type=Path)
    cli.add_argument("--replay", type=Path)
    cli.add_argument("--replay-git")
    args = cli.parse_args()
    require(not args.out.exists(), "Use a new output directory")
    meta, tables = evaluate(args.run, args.replay, args.replay_git)
    args.out.mkdir(parents=True, mode=0o700)
    for name, records in tables.items():
        if records:
            write_csv(args.out / (name + ".csv"), records)
    meta["outputs"] = {p.name: digest(p) for p in sorted(args.out.glob("*.csv"))}
    (args.out / "manifest.json").write_text(json.dumps(meta, indent=2, sort_keys=True)+"\n")
    print(f"{PROTOCOL}: {len(tables['per_question'])} records. Wrote {args.out}")


if __name__ == "__main__":
    main()
