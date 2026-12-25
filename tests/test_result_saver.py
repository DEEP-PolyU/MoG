from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from models.retriever.retrieval_utils.result_saver import ResultSaver


class ResultSaverTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.manifest = {"model": "offline-test", "graph": "a", "code": "a"}

    def make_run(self, resume=None, manifest=None):
        return ResultSaver("demo", "MoG", "agent", self.root, resume, "MoGRetrieval", 20,
                           self.manifest if manifest is None else manifest)

    @staticmethod
    def row(index, correct):
        return {"question_id": f"demo_{index}", "correct": correct, "question": "Question",
                "ground_truth": "reference", "generated_answer": "answer"}

    def test_fresh_runs_never_skip_old_questions_or_share_paths(self):
        first = self.make_run()
        row = self.row(0, 1)
        first.save_question(row, row)
        before = first.result_file.read_bytes()
        new = self.make_run()
        self.assertNotEqual(first.result_file, new.result_file)
        self.assertFalse(new.is_processed("demo_0"))
        new_row = self.row(0, 0)
        new.save_question(new_row, new_row)
        self.assertEqual(first.result_file.read_bytes(), before)

    def test_explicit_resume_copies_completed_only_and_counts_their_labels(self):
        first = self.make_run()
        row = self.row(0, 1)
        first.save_question(row, row)
        first._append(first.retrieval_file, self.row(1, 0))
        with first.result_file.open("a", encoding="utf-8") as stream:
            stream.write('{"question_id":')
        before = first.result_file.read_bytes()

        resumed = self.make_run(resume=first.result_file)
        self.assertEqual(resumed.get_processed_question_ids(), {"demo_0"})
        new_row = self.row(1, 0)
        resumed.save_question(new_row, new_row)
        self.assertEqual(resumed.finalize(1.0, 2)["accuracy"], 0.5)
        self.assertEqual(first.result_file.read_bytes(), before)

    def test_rejects_mismatched_manifest_and_legacy_resume(self):
        first = self.make_run()
        row = self.row(0, 1)
        first.save_question(row, row)
        with self.assertRaisesRegex(ValueError, "manifest differs"):
            self.make_run(resume=first.result_file, manifest={**self.manifest, "graph": "b"})
        old = self.root / "legacy_results.jsonl"
        old.write_bytes(first.result_file.read_bytes())
        with self.assertRaisesRegex(ValueError, "requires a run manifest"):
            self.make_run(resume=old)

    def test_refuses_mismatched_result_and_retrieval(self):
        run = self.make_run()
        with self.assertRaisesRegex(ValueError, "disagree"):
            run.save_question(self.row(0, 1), self.row(0, 0))
        self.assertFalse(run.result_file.exists())


if __name__ == "__main__":
    unittest.main()
