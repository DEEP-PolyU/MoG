"""Compare two already judged paired runs (one dataset and mode) without generation."""
import argparse
import json
from pathlib import Path
from statistics import mean

from .metrics import PROTOCOL, answer_metrics, paired_accuracy, require, support_change
from .score import MODEL, digest


def load_records(path):
    data = [json.loads(line) for line in path.read_bytes().splitlines() if line.strip()]
    require(data and all(r["model"] == r["judge_model"] == MODEL for r in data), "Wrong model")
    return data


def compare(candidate, reference, support=None, iterations=10000, seed=2990):
    settings = {(r["dataset"], r["mode"], r["model"], r["judge_model"])
                for group in (candidate, reference) for r in group}
    require(len(settings) == 1, "Use the same dataset, mode, generator and judge")
    ds, mode, model, judge = settings.pop()
    report = dict(protocol=PROTOCOL, dataset=ds, mode=mode, model=model, judge=judge,
                  **paired_accuracy(candidate, reference, iterations, seed))
    for side, records in (("candidate", candidate), ("reference", reference)):
        scored = [answer_metrics(r) for r in records]
        report[side] = {m + "_pct": 100 * mean(r[m] for r in scored) for m in ("acc", "match", "em", "f1")}
        if all("prompt_tokens" in r for r in records):
            report[side]["input_per_question"] = mean(r["prompt_tokens"] for r in records)
    if support is not None:
        first = {r["question_id"]: r for r in reference}
        differences = []
        for r in candidate:
            qid = r["question_id"]
            groups = support[ds]["support"][qid]
            require(groups and all(groups), "Missing support groups")
            differences.append(support_change(first[qid]["final_chunk_ids"], r["final_chunk_ids"], groups))
        report["support_per_question"] = {k: mean(row[k] for row in differences) for k in differences[0]}
    return report


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("candidate", "reference", "out"):
        cli.add_argument("--" + name, type=Path, required=True)
    cli.add_argument("--support", type=Path)
    args = cli.parse_args()
    result = compare(load_records(args.candidate), load_records(args.reference),
                     json.loads(args.support.read_bytes()) if args.support else None)
    result["sha256"] = {k: digest(p) for k, p in vars(args).items() if k != "out" and p}
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
