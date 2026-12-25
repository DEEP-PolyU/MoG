import json
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from ...utils import logger
from ...utils.artifacts import atomic_writer


class ResultSaver:
    def __init__(self, dataset_name, algorithm, mode, results_dir="results", resume_from=None,
                 retrieval_mode="", top_k=50, run_manifest=None):
        self.dataset_name = dataset_name
        self.algorithm = algorithm
        self.mode = mode
        self.timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        self.run = {
            "format": 1,
            "dataset": dataset_name,
            "algorithm": algorithm,
            "mode": mode,
            "retrieval_mode": retrieval_mode,
            "top_k": top_k,
            "manifest": run_manifest,
        }
        previous = self._read_resume(Path(resume_from)) if resume_from else []
        run_id = f"{self.timestamp}_{uuid4().hex}"
        directory = Path(results_dir) / dataset_name / retrieval_mode
        self.result_file = directory / f"{dataset_name}_{algorithm}_topK-{top_k}_{run_id}_results.jsonl"
        self.retrieval_file = self._retrieval_path(self.result_file)
        self.saved_count = 0
        self.correct_count = 0
        self.processed_question_ids = set()

        with atomic_writer(self._sidecar(self.result_file, "run")) as stream:
            json.dump(self.run, stream, indent=2, ensure_ascii=False)
            stream.write("\n")

        for result, retrieval in previous:
            self.save_question(result, retrieval)
        if resume_from:
            logger.info(f"Resuming {len(previous)} complete questions from {resume_from}")
        logger.info(f"Results will be written to {self.result_file}")

    @staticmethod
    def _sidecar(result_file, suffix):
        prefix = result_file.name.removesuffix("_results.jsonl")
        return result_file.with_name(f"{prefix}_{suffix}.json")

    @staticmethod
    def _retrieval_path(result_file):
        prefix = result_file.name.removesuffix("_results.jsonl")
        return result_file.parent / "retrieved_contents" / f"{prefix}_retrieval.jsonl"

    @staticmethod
    def _read_jsonl(path):
        rows = {}
        if not path.is_file():
            return rows
        with path.open("rb") as stream:
            for line_number, line in enumerate(stream, start=1):
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except (json.JSONDecodeError, UnicodeDecodeError) as exc:
                    if not line.endswith(b"\n"):
                        logger.warning(f"Ignoring incomplete final record in {path}")
                        break
                    raise ValueError(f"Invalid JSONL at {path}:{line_number}") from exc
                if not isinstance(row, dict):
                    raise ValueError(f"Expected a JSON object at {path}:{line_number}")
                if row.get("type") == "summary":
                    continue
                qid = row.get("question_id")
                if not isinstance(qid, str) or not qid or qid in rows:
                    raise ValueError(f"Missing or duplicate question_id at {path}:{line_number}")
                rows[qid] = row
        return rows

    def _read_resume(self, source):
        manifest_path = self._sidecar(source, "run")
        if not source.is_file():
            raise FileNotFoundError(f"Resume result file does not exist: {source}")
        if self.run["manifest"] is None or not manifest_path.is_file():
            raise ValueError("Resume requires a run manifest created by this version of MoG")
        saved_run = json.loads(manifest_path.read_text(encoding="utf-8"))
        if saved_run != self.run:
            raise ValueError("Resume manifest differs from the current code, model, inputs or settings")

        results = self._read_jsonl(source)
        retrievals = self._read_jsonl(self._retrieval_path(source))
        return [(result, retrievals[qid]) for qid, result in results.items() if qid in retrievals]

    @staticmethod
    def _append(path, row):
        path.parent.mkdir(parents=True, exist_ok=True)
        line = json.dumps({k: v for k, v in row.items() if k != "timestamp"}, ensure_ascii=False)
        with path.open("a", encoding="utf-8") as stream:
            stream.write(line + "\n")

    def save_question(self, result, retrieval):
        qid = result["question_id"]
        if qid in self.processed_question_ids:
            raise ValueError(f"Question already saved: {qid}")
        fields = ("question_id", "correct", "question", "ground_truth", "generated_answer")
        if any(result.get(field) != retrieval.get(field) for field in fields):
            raise ValueError(f"Prediction and retrieval record disagree for {qid}")
        if result.get("correct") not in (0, 1):
            raise ValueError(f"Invalid correct value for {qid}")

        # A resume only skips questions present in both files.
        self._append(self.retrieval_file, retrieval)
        self._append(self.result_file, result)
        self.processed_question_ids.add(qid)
        self.saved_count += 1
        self.correct_count += int(result["correct"])

    def is_processed(self, question_id):
        return question_id in self.processed_question_ids

    def get_processed_question_ids(self):
        return self.processed_question_ids.copy()

    def finalize(self, total_time, total_questions):
        accuracy = self.correct_count / self.saved_count if self.saved_count else None
        summary = {
            "total_questions": total_questions,
            "saved_questions": self.saved_count,
            "correct": self.correct_count,
            "accuracy": accuracy,
            "current_run_seconds": round(total_time, 3),
        }
        with atomic_writer(self._sidecar(self.result_file, "summary")) as stream:
            json.dump(summary, stream, indent=2)
            stream.write("\n")
        logger.info(f"Finalized {self.result_file} with {self.saved_count}/{total_questions} questions")
        return summary

    def get_result_file_path(self):
        return str(self.result_file)

    def get_stats(self):
        return {
            "dataset": self.dataset_name,
            "algorithm": self.algorithm,
            "mode": self.mode,
            "timestamp": self.timestamp,
            "saved_count": self.saved_count,
            "result_file": str(self.result_file),
        }
