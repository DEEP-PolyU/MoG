import argparse
from collections import Counter
import gzip
import hashlib
import json
import os
from pathlib import Path

from mog_passage_coverage import CoverageSelector, CoverageWeights
from tools.flash_eval.metrics import evidence_metrics, evidence_summary


def read(path):
    return json.loads(path.read_bytes())


def sealed(path):
    payload = read(path)
    wire = json.dumps(payload["data"], ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
    if hashlib.sha256(wire.encode()).hexdigest() != payload["sha256"]:
        raise ValueError(f"Corrupt checkpoint {path}")
    return payload["data"]


def benchmark(args):
    os.environ["PYTHON_DOTENV_DISABLED"] = "1"
    from models.utils.chunk_store import read_chunks

    data = args.study
    dataset = args.dataset
    manifest = read(data / "manifest.json")
    with args.chunks.open("rb") as source:
        chunks_hash = hashlib.file_digest(source, "sha256").hexdigest()
    expected_hash = manifest["datasets"][dataset]["graph"]["inputs"]["chunks_sha256"]
    if chunks_hash != expected_hash:
        raise ValueError("Chunk file differs from this study's manifest")
    selector = CoverageSelector(read_chunks(args.chunks), CoverageWeights.from_file(args.weights))
    labels = read(data / "input" / f"{dataset}_support.json")
    run_id = sealed(data / "run.json")["run_id"]
    ids = json.loads(args.ids.read_bytes())
    if not isinstance(ids, list) or len(ids) != len(set(ids)) or not ids or not set(ids) <= labels.keys():
        raise ValueError("Use a nonempty JSON list of unique question IDs from this dataset")
    heard = Counter()
    baseline, candidate = [], []
    with gzip.open(args.output, "xt", encoding="utf-8") as output:
        for qid in ids:
            prediction = sealed(data / "cases" / qid / "prediction.json")
            if (prediction["run_id"] != run_id or prediction["question_id"] != qid
                    or prediction["dataset"] != dataset or prediction["ircotstep"] != 0):
                raise ValueError(f"Wrong experimental settings for {qid}")
            selected = selector.from_retrieval_trace(prediction)
            initial = prediction["final_chunk_ids"]
            triples = prediction["final_triples"]
            if len(selected) != len(initial) or len(triples) != len(set(triples)):
                raise ValueError(f"Inconsistent context size on {qid}")
            pool = {hit["id"] for step in prediction["telemetry"]["steps"] for hit in step["chunk_ranking"]}
            old = evidence_metrics(initial, pool, labels[qid])
            new = evidence_metrics(selected, pool, labels[qid])
            baseline.append(old)
            candidate.append(new)
            heard["questions"] += 1
            heard["subqueries"] += len(prediction["sub_questions"])
            heard["replaced"] += len(set(selected) - set(initial))
            result = dict(question_id=qid, baseline_chunk_ids=initial,
                          candidate_chunk_ids=selected, unchanged_triples=triples,
                          old_hits=old["hits"], new_hits=new["hits"], evidence_groups=old["n_gold"])
            print(json.dumps(result, ensure_ascii=False, allow_nan=False), file=output)
    return dict(dataset=dataset, counts=heard, baseline=evidence_summary(baseline),
                candidate=evidence_summary(candidate))


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description="Replay a frozen final-passage selector on saved MoG predictions.")
    parser.add_argument("--study", type=Path, required=True)
    parser.add_argument("--dataset", choices=("hotpot", "2wiki", "musique"), required=True)
    parser.add_argument("--chunks", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--ids", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    print(json.dumps(benchmark(parser.parse_args()), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
