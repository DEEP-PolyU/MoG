from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from models.retriever.mixture_of_graph_question_answer_pipeline import MixtureOfGraphQuestionAnswerPipeline
from models.retriever.modules.graph_agentic_decomposer import GraphAgenticDecomposer


class QAContextTests(unittest.TestCase):
    def test_base_and_ircot_prompts_keep_complete_triples(self):
        model = SimpleNamespace(call_api=unittest.mock.Mock(
            side_effect=["France", "Initial answer", "The new query is: Which city?", "Final answer"],
        ))
        config = SimpleNamespace(output=SimpleNamespace(results_dir="unused"))
        with patch("models.retriever.mixture_of_graph_question_answer_pipeline.LLMCompletionCall",
                   return_value=model):
            pipeline = MixtureOfGraphQuestionAnswerPipeline(config)
        result = SimpleNamespace(final_chunk_ids=["a"], final_triples=[("Paris", "in", "France")],
                                 final_triple_paths=[], activated_experts=[])
        retriever = SimpleNamespace(retrieve=lambda *_args, **_kwargs: result, chunk_id2text={"a":"A passage"})
        subs, trace, *_ = pipeline.iterative_subquestions_processing(
            retriever, ["Which country?"], 20, "Where is Paris?",
        )
        answer, _, steps, _ = pipeline.final_query_processing(
            retriever, subs, "Where is Paris?", 20, trace[0], "MoGRetrieval_irCoT-1",
        )
        self.assertEqual(answer, "Final answer")
        self.assertEqual(steps, 1)
        self.assertEqual(trace[0]["retrieved_triples"], ["(Paris, in, France)"])
        self.assertEqual(model.call_api.call_count, 4)
        for call in model.call_api.call_args_list:
            prompt = call.args[0]
            self.assertIn("(Paris, in, France)", prompt)
            self.assertNotIn("((, P, a)", prompt)

    def test_bad_decomposition_still_retrieves_original_question(self):
        config = SimpleNamespace(output=SimpleNamespace(results_dir="unused"))
        with TemporaryDirectory() as directory:
            schema = Path(directory) / "schema.json"
            schema.write_text("{}", encoding="utf-8")
            with patch("models.retriever.modules.graph_agentic_decomposer.call_llm_api.LLMCompletionCall") as factory:
                decomposer = GraphAgenticDecomposer("demo", config)
                for invalid in ("[]", '{"sub_questions":null}', '[{"sub-question":" "}]', "[42]"):
                    with self.subTest(invalid=invalid):
                        factory.return_value.call_api.return_value = invalid
                        self.assertEqual(decomposer.question_decomposition("Where is Paris?", schema),
                                         ["Where is Paris?"])
                factory.return_value.call_api.return_value = '["First?", {"sub-question":"Second?"}]'
                self.assertEqual(decomposer.question_decomposition("Original?", schema), ["First?", "Second?"])


if __name__ == "__main__":
    unittest.main()
