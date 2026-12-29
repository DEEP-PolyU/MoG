from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import torch
from unittest.mock import Mock, patch

from models.retriever.mixture_of_graph_question_answer_pipeline import (
    CHAIN_FINAL_INSTRUCTION, FLASH_FINAL_INSTRUCTION, MixtureOfGraphQuestionAnswerPipeline,
)
from models.retriever.modules.graph_agentic_decomposer import GraphAgenticDecomposer
from models.retriever.retrieval_utils.final_passage_ranker import (
    FinalPassageRanker, _evidence_anchors, _refine_tail,
)


class QAContextTests(unittest.TestCase):
    @staticmethod
    def make_pipeline(responses):
        model = SimpleNamespace(call_api=Mock(side_effect=responses))
        retrieval = SimpleNamespace(final_context_top_k=20, final_original_question_slots=6,
                                    final_step_rerank=True, final_refine_tail=True)
        config = SimpleNamespace(output=SimpleNamespace(results_dir="unused"), retrieval=retrieval)
        with patch("models.retriever.mixture_of_graph_question_answer_pipeline.LLMCompletionCall",
                   return_value=model):
            return MixtureOfGraphQuestionAnswerPipeline(config), model

    @staticmethod
    def make_embeddings(scores):
        return SimpleNamespace(
            get_chunk_embedding=lambda chunk_id: scores.get(chunk_id),
            encode_query=Mock(return_value="original question vector"),
            batch_chunk_similarity=Mock(
                side_effect=lambda *, query_embedding, chunk_id_list: {
                    chunk_id: scores[chunk_id] for chunk_id in chunk_id_list
                },
            ),
        )

    def test_base_and_ircot_prompts_keep_complete_triples(self):
        pipeline, model = self.make_pipeline(
            ["France", "Initial answer", "The new query is: Which city?", "Final answer"],
        )
        result = SimpleNamespace(final_chunk_ids=["a"], final_triples=[("Paris", "in", "France")],
                                 final_triple_paths=[], activated_experts=[])
        additional = SimpleNamespace(**{**vars(result), "final_chunk_ids": ["a", "b"]})
        embeddings = self.make_embeddings({"a": 0.4, "b": 0.9})
        retriever = SimpleNamespace(
            retrieve=Mock(side_effect=[result, additional]),
            chunk_id2text={"a": "First passage.", "b": "Additional passage."},
            chunk_embedding_manager=embeddings,
        )
        subs, trace, *_ = pipeline.iterative_subquestions_processing(
            retriever, ["Which country?"], 20, "Where is Paris?",
        )
        answer, _, steps, _, selected = pipeline.final_query_processing(
            retriever, subs, "Where is Paris?", 20, trace[0], "MoGRetrieval_irCoT-1",
            per_step_chunk_ids=[trace[0]["retrieved_chunks"]],
        )
        self.assertEqual(answer, "Final answer")
        self.assertEqual(steps, 1)
        self.assertEqual(selected, ["b", "a"])
        self.assertEqual(trace[0]["retrieved_triples"], ["(Paris, in, France)"])
        self.assertEqual(model.call_api.call_count, 4)
        prompts = [call.args[0] for call in model.call_api.call_args_list]
        self.assertNotIn("Additional passage.", prompts[-2])
        self.assertLess(prompts[-1].index("Additional passage."), prompts[-1].index("First passage."))
        embeddings.encode_query.assert_called_once_with("Where is Paris?")
        self.assertEqual(
            [call.kwargs["chunk_id_list"] for call in embeddings.batch_chunk_similarity.call_args_list],
            [["a"], ["b"]],
        )
        for call in model.call_api.call_args_list:
            prompt = call.args[0]
            self.assertIn("(Paris, in, France)", prompt)
            self.assertNotIn("((, P, a)", prompt)

    def test_flash_reasoning_only_changes_the_standalone_final_answer(self):
        pipeline, model = self.make_pipeline([
            "short answer", "first draft", "So the answer is: enough", "final answer",
        ])
        pipeline.config.retrieval.flash_final_reasoning = True
        retriever = SimpleNamespace(chunk_id2text={"a": "Evidence."},
                                    chunk_embedding_manager=self.make_embeddings({"a": .5}),
                                    retrieve=Mock())
        trace = {"retrieved_chunks": ["a"], "retrieved_triples": [], "retrieved_triple_paths": []}
        sub = [{"step": 1, "sub_question": "Where?", "retrieval_query": "Where?", "answer": "Here"}]
        *_, selected = pipeline.final_query_processing(
            retriever, sub, "Which place?", 20, trace, "MoGConditionalRetrieval",
            per_step_chunk_ids=[["a"]],
        )
        self.assertEqual(selected, ["a"])
        self.assertTrue(model.call_api.call_args.args[0].endswith(FLASH_FINAL_INSTRUCTION + "\n"))
        self.assertEqual(model.call_api.call_args.kwargs, {"thinking": True})
        pipeline.final_query_processing(
            retriever, sub, "Which place?", 20, trace, "MoGConditionalRetrieval_irCoT-1",
            per_step_chunk_ids=[["a"]],
        )
        initial = model.call_api.call_args_list[1]
        self.assertTrue(initial.args[0].endswith(CHAIN_FINAL_INSTRUCTION + "\n"))
        self.assertTrue(all(not call.kwargs for call in model.call_api.call_args_list[1:]))
        retriever.retrieve.assert_not_called()

    def test_final_prompt_ranks_a_deduplicated_union_against_the_original_question(self):
        pipeline, model = self.make_pipeline(["First answer", "Second answer", "Final answer"])
        original = "How are the two places connected?"
        first_ids = [f"first-{i:02d}" for i in range(20)]
        texts = {chunk_id: f"Passage {i:02d} from the first step." for i, chunk_id in enumerate(first_ids)}
        texts.update({"copy": "Passage 19   from the first step.", "late": "The connection between both places."})
        scores = {chunk_id: 0.2 + i / 100 for i, chunk_id in enumerate(first_ids)}
        scores.update({"copy": scores[first_ids[-1]], "late": 0.99})
        embeddings = self.make_embeddings(scores)
        initial = SimpleNamespace(final_chunk_ids=first_ids, final_triples=[("A", "linked", "B")],
                                  final_triple_paths=["A -> B"], activated_experts=[])
        second = SimpleNamespace(**{**vars(initial), "final_chunk_ids": ["copy", first_ids[-1], "late"]})
        retriever = SimpleNamespace(retrieve=Mock(side_effect=[initial, second]), chunk_id2text=texts,
                                    chunk_embedding_manager=embeddings)
        subs, trace, *_ = pipeline.iterative_subquestions_processing(
            retriever, ["First sub-question?", "Second sub-question?"], 20, original,
        )
        combined = {field: trace[0][field] + trace[1][field] for field in trace[0]}
        answer, _, _, _, selected = pipeline.final_query_processing(
            retriever, subs, original, 20, combined, "MoGConditionalRetrieval",
            per_step_chunk_ids=[row["retrieved_chunks"] for row in trace],
        )
        final_prompt = model.call_api.call_args.args[0]
        self.assertEqual(answer, "Final answer")
        self.assertEqual(selected, ["late", *reversed(first_ids[15:]), *reversed(first_ids[:14])])
        self.assertEqual(final_prompt.count("\nChunk "), 20)
        self.assertEqual(final_prompt.count("(A, linked, B)"), 1)
        self.assertNotIn("A -> B", final_prompt)
        self.assertNotIn("Triple Paths:", final_prompt)
        self.assertIn(texts[first_ids[0]], final_prompt)
        self.assertNotIn(texts[first_ids[14]], final_prompt)
        self.assertIn(texts[first_ids[0]], model.call_api.call_args_list[0].args[0])
        self.assertIn("Sub-answer: First answer", final_prompt)
        self.assertIn("Sub-answer: Second answer", final_prompt)
        self.assertEqual([call.args[0] for call in retriever.retrieve.call_args_list],
                         ["First sub-question?", "First answer, Second sub-question?"])
        embeddings.encode_query.assert_called_once_with(original)
        self.assertEqual(embeddings.batch_chunk_similarity.call_args.kwargs["chunk_id_list"], [*first_ids, "late"])

    def test_high_original_ranks_and_distinct_passages_from_each_step_get_slots(self):
        texts = {"a": "One", "alias": " One ", "b": "Two", "c": "Three", "d": "Four", "e": "Five"}
        scores = {"a": 0.99, "alias": 0.99, "b": 0.9, "c": 0.8, "d": 0.7, "e": 0.6}
        ranker = FinalPassageRanker("Question?", texts, self.make_embeddings(scores), 3)
        ranker.add(texts)
        step_lists = [["a", "d", "b"], ["alias", "e", "c"]]

        self.assertEqual(ranker.top_ids(step_lists, original_slots=1), ["a", "d", "e"])
        self.assertEqual(ranker.top_ids(step_lists, original_slots=2), ["a", "b", "d"])
        self.assertEqual(ranker.top_ids(step_lists, original_slots=3), ["a", "b", "c"])

    def test_ircot_list_can_reserve_a_passage_in_the_final_context(self):
        pipeline, model = self.make_pipeline(["Initial", "The new query is: Follow-up?", "Final"])
        pipeline.config.retrieval.final_context_top_k = 3
        pipeline.config.retrieval.final_original_question_slots = 1
        first_passages = ["a", "b", "c"]
        first = {"retrieved_chunks": first_passages, "retrieved_triples": [], "retrieved_triple_paths": []}
        retriever = SimpleNamespace(
            retrieve=Mock(return_value=SimpleNamespace(final_chunk_ids=["bridge"], final_triples=[],
                                                       final_triple_paths=[], activated_experts=[])),
            chunk_id2text={"a": "one", "b": "two", "c": "three", "bridge": "four"},
            chunk_embedding_manager=self.make_embeddings({"a": 0.99, "b": 0.9, "c": 0.8, "bridge": 0.1}),
        )

        _, _, _, _, selected = pipeline.final_query_processing(
            retriever, [], "Question?", 20, first, "MoGConditionalRetrieval_irCoT-1",
            per_step_chunk_ids=[first_passages],
        )

        self.assertEqual(selected, ["a", "b", "bridge"])
        self.assertIn("Chunk 3: four", model.call_api.call_args.args[0])

    def test_augmented_query_recovers_bridge_without_changing_step_contexts(self):
        pipeline, model = self.make_pipeline(["Cedar Valley", "Ava", "Final", "Control"])
        pipeline.config.retrieval.final_context_top_k = 3
        pipeline.config.retrieval.final_original_question_slots = 1
        first = SimpleNamespace(final_chunk_ids=["lead", "anchor"], final_triples=[],
                                final_triple_paths=[], activated_experts=[])
        second = SimpleNamespace(**{**vars(first), "final_chunk_ids": ["other", "copy", "bridge"]})
        texts = {"anchor": "The tallest peak.", "lead": "Elevation data.", "other": "Unrelated place.",
                 "copy": "Elevation  data.", "bridge": "Cedar Valley was settled by Ava."}
        embeddings = self.make_embeddings({"anchor": 0.9, "lead": 0.8, "copy": 0.8, "other": 0.6, "bridge": 0.2})
        retriever = SimpleNamespace(retrieve=Mock(side_effect=[first, second]), chunk_id2text=texts,
                                    chunk_embedding_manager=embeddings)
        original = "Who settled near the tallest peak?"
        subs, trace, *_ = pipeline.iterative_subquestions_processing(
            retriever, ["Which region?", "Who lived there?"], 20, original,
        )
        groups = [step["retrieved_chunks"] for step in trace]
        combined = {key: trace[0][key] + trace[1][key] for key in trace[0]}
        self.assertEqual(subs[1]["retrieval_query"], "Cedar Valley, Who lived there?")
        self.assertIn("Chunk 1: Unrelated place.", model.call_api.call_args.args[0])
        for enabled, expected in ((True, "bridge"), (False, "other")):
            pipeline.config.retrieval.final_step_rerank = enabled
            *_, selected = pipeline.final_query_processing(
                retriever, subs, original, 20, combined, "MoGConditionalRetrieval", per_step_chunk_ids=groups,
            )
            self.assertEqual(selected, ["anchor", "lead", expected])
            self.assertIn(f"Chunk 3: {texts[expected]}", model.call_api.call_args.args[0])
        self.assertEqual(groups, [["lead", "anchor"], ["other", "copy", "bridge"]])
        self.assertEqual(retriever.retrieve.call_count, 2)

    def test_final_ranking_boosts_original_question_terms_in_the_merged_pool(self):
        texts = {
            "dense-only": "A Hudson County city was chartered.",
            "support": "Hoboken was founded in 1849.",
        }
        embeddings = self.make_embeddings({"dense-only": 0.84, "support": 0.73})
        ranker = FinalPassageRanker("When was Hoboken founded?", texts, embeddings, 1)
        ranker.add(["dense-only"])
        self.assertEqual(ranker.top_ids(), ["dense-only"])
        ranker.add(["support"])
        self.assertEqual(ranker.top_ids(), ["support"])
        embeddings.encode_query.assert_called_once_with("When was Hoboken founded?")

    def test_cross_step_terms_can_promote_a_link_without_duplicating_text_aliases(self):
        texts = {"a": "Peak", "b": "Trail to hill", "c": "Trail to Cedar Valley",
                 "alias": "Trail  to Cedar Valley", "d": "Cedar Valley location"}
        scores = {"a": 0.9, "b": 0.8, "c": 0.4, "alias": 0.4, "d": 0.6}
        ranker = FinalPassageRanker("Peak?", texts, self.make_embeddings(scores), 3)
        ranker.add(texts)
        lists = [["b", "c"], ["d", "alias"]]
        self.assertEqual(ranker.top_ids(lists, original_slots=1), ["a", "b", "d"])
        queries = ["Trail?", "Cedar Valley location?"]
        self.assertEqual(ranker.top_ids(lists, original_slots=1, step_queries=queries), ["a", "d", "c"])
        self.assertEqual(ranker.top_ids(lists, original_slots=1, step_queries=["Trail?", None]),
                         ["a", "b", "d"])

    def test_tail_keeps_the_core_and_requires_both_ranks_for_a_near_miss(self):
        order = ["anchor", "core", "shared", "weak", "rescue", "other"]
        ranked = ["anchor", "rescue", "weak", "core", "shared", "other"]
        groups = [["anchor", "rescue", "shared", "other", "core", "weak"]]
        self.assertEqual(_refine_tail(order, groups, ranked, 1, 4, []),
                         ["anchor", "core", "shared", "rescue"])
        self.assertEqual(_refine_tail(order, groups, order, 1, 4, []), order[:4])
        self.assertEqual(_refine_tail(order, [order], ranked, 1, 4, []), order[:4])
        self.assertEqual(_refine_tail(order, groups, ranked, 3, 4, ["other", "rescue"]),
                         ["anchor", "core", "shared", "other"])

    def test_shared_name_requires_unique_corroboration_outside_the_named_passages(self):
        head = "The book includes several detailed maps of Cedar Valley."
        first = "History of Cedar Valley describes the settlement in Cedar Valley."
        second = "Geography of Cedar Valley covers the rivers of Cedar Valley."
        texts = [head, first, second]
        self.assertEqual(_evidence_anchors("Who settled there?", ["Which town?"], texts, 1),
                         [first, second])
        for query, passages in [
                ("cedar valley", texts), ("town", ["Another place", first, second]),
                ("town", [head, first, "Geography of Cedar Valley"]),
                ("town", texts + ["Climate of Cedar Valley near Cedar Valley"])]:
            self.assertEqual(_evidence_anchors("Where?", [query], passages, 1), [])

    def test_unique_acronym_expansion_respects_aliases_and_v2_switch(self):
        texts = {"a": "Background.", "b": "Second.", "c": "Third.", "d": "Royal Air Museum.",
                 "alias": "Royal  Air Museum."}
        ranker = FinalPassageRanker("Who founded RAM?", texts,
                                    self.make_embeddings(dict(a=.8, b=.7, c=.6, d=.5, alias=.4)), 3)
        ranker.add(texts)
        groups = [["a", "b", "c", "d"], ["a", "b", "c", "alias"]]
        kwargs = dict(original_slots=1, step_queries=["Where?", "When?"])
        self.assertEqual(ranker.top_ids(groups, refine_tail=False, **kwargs), ["a", "b", "c"])
        self.assertEqual(ranker.top_ids(groups, **kwargs), ["a", "b", "d"])
        self.assertEqual(ranker.top_ids(groups, original_slots=1, step_queries=["Where?", None]),
                         ["a", "b", "c"])
        self.assertEqual(_evidence_anchors("RAM?", [], ["Royal Air Museum", "River Art Map"], 1), [])

    def test_twenty_each_and_ircot_reranks_added_triples_by_original_question(self):
        pipe, model = self.make_pipeline(["draft", "The new query is: next?", "So the answer is: yes", "yes"])
        ids = [str(i) for i in range(22)]
        facts = [f"(City, region {i}, country)" for i in range(22)]
        extra = "(City, region, disputed, country)"
        embeddings = self.make_embeddings({cid: float(cid) for cid in ids})
        embeddings.encode_query.return_value = torch.tensor([1., 0.])
        vectors = {f: [float(i), 1.] for i, f in enumerate(facts)}
        vectors[extra] = [30., 1.]
        embeddings.qa_encoder = Mock()
        embeddings.qa_encoder.encode.side_effect = lambda seq, **kw: torch.tensor([vectors[t] for t in seq])
        result = SimpleNamespace(final_chunk_ids=[], final_triples=[extra, facts[0]],
                                 final_triple_paths=["hidden -> facts"], activated_experts=[])
        retriever = SimpleNamespace(retrieve=Mock(return_value=result), chunk_embedding_manager=embeddings,
                                    chunk_id2text={i: f"Text {i}" for i in ids})
        trace = []
        pool = dict(retrieved_chunks=ids, retrieved_triples=[*facts, facts[0], "(City,  region 2, country)"],
                    retrieved_triple_paths=["hidden -> facts"])
        pipe.final_query_processing(retriever, [], "original?", 20, pool,
                                    "MoGConditionalRetrieval_irCoT-5", context_trace=trace)
        self.assertEqual([len(c["chunk_ids"]) for c in trace], [20, 20])
        self.assertEqual(trace[0]["triples"], facts[:1:-1])
        self.assertEqual(trace[1]["triples"], [extra, *facts[:2:-1]])
        embeddings.encode_query.assert_called_once_with("original?")
        self.assertEqual([c.args[0] for c in embeddings.qa_encoder.encode.call_args_list], [facts, [extra]])
        for call, ctx in zip(model.call_api.call_args_list, [trace[0], trace[0], trace[1], trace[1]], strict=True):
            prompt = call.args[0]
            self.assertIn("Triples:\n" + ", ".join(ctx["triples"]) + "\nChunks:", prompt)
            self.assertNotIn("hidden -> facts", prompt)
            self.assertNotIn(facts[0], prompt)

    def test_final_triples_without_chunks_have_deterministic_ties_and_no_padding(self):
        pipe, model = self.make_pipeline(["yes"])
        embeddings = self.make_embeddings({})
        embeddings.encode_query.return_value = torch.tensor([1., 0.])
        embeddings.qa_encoder = Mock()
        embeddings.qa_encoder.encode.return_value = torch.tensor([[1., 0.], [2., 0.]])
        retriever = SimpleNamespace(chunk_id2text={}, chunk_embedding_manager=embeddings)
        trace = []
        pool = dict(retrieved_chunks=[], retrieved_triples=["(B, in, C)", "(A, in, D)", "(A, in, D)"])
        pipe.final_query_processing(retriever, [], "original?", 20, pool, "MoGConditionalRetrieval",
                                    context_trace=trace)
        self.assertEqual(trace, [dict(chunk_ids=[], triples=["(A, in, D)", "(B, in, C)"])])
        embeddings.encode_query.assert_called_once_with("original?")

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
