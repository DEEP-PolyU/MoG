from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import networkx as nx
import numpy as np

from config.config_loader import ConditionalRetrievalConfig, ConfigManager
from models.retriever.modules.conditional_index import ConditionalGraphIndex
from models.retriever.modules.conditional_retriever import ConditionalRetriever


class FixtureEncoder:
    def get_sentence_embedding_dimension(self):
        return 4

    @staticmethod
    def encode(texts, **kwargs):
        return np.stack([entity_vector(int(text.split()[1])) for text in texts])


def entity_vector(row):
    group = max(0, (row - 6) // 4) % 4
    return np.eye(4, dtype=np.float32)[group]


def make_graph():
    graph = nx.MultiDiGraph()
    embeddings = {}
    for row in range(24):
        entity = f"entity_{row:02d}"
        source = f"chunk_{row:02d}"
        graph.add_node(entity, label="entity", properties={"name": f"Entity {row}", "chunk id": source})
        embeddings[entity] = entity_vector(row)
        for relation in range(3):
            attribute = f"attribute_{row:02d}_{relation}"
            graph.add_node(attribute, label="attribute", properties={"name": f"Fact {relation}"})
            graph.add_edge(entity, attribute, relation=f"relation_{relation}", source_chunk_ids=[source])
    return graph, embeddings


class ConditionalRetrievalTests(unittest.TestCase):
    def setUp(self):
        graph, embeddings = make_graph()
        self.graph = graph
        self.encoder = FixtureEncoder()
        self.embeddings = embeddings
        self.index = ConditionalGraphIndex(graph, embeddings, self.encoder, None)
        self.settings = ConditionalRetrievalConfig(
            adjacency_budget_pct=10, shards_per_hub=4, selected_shards_per_hub=1,
        )
        self.hubs = (self.nodes(0, 4), self.nodes(2, 6), self.nodes(6, 22))
        self.experts = {"Expert_1":self.nodes(0, 2), "Expert_2":self.nodes(0, 2),
                        "Expert_3":self.nodes(5, 24)}
        self.retriever = ConditionalRetriever(self.index, self.hubs, self.experts,
                                              self.settings, self.chunk_ids())

    @staticmethod
    def nodes(first, stop):
        return {f"entity_{i:02d}" for i in range(first, stop)}

    @staticmethod
    def chunk_ids():
        return [f"chunk_{i:02d}" for i in range(24)]

    def test_actual_search_rows_and_neighbors_are_charged_before_fusion(self):
        with patch.object(self.index, "search_entities", wraps=self.index.search_entities) as entities, patch.object(
            self.index, "search_triples", wraps=self.index.search_triples,
        ) as triples, patch.object(self.index, "score_adjacent", wraps=self.index.score_adjacent) as adjacency:
            scope = self.retriever.retrieve(entity_vector(6), 4).scope
        e_rows = sum(len(call.args[0].entities) for call in entities.call_args_list)
        t_rows = sum(len(call.args[0].triples) for call in triples.call_args_list)
        a_rows = sum(len(call.args[0]) for call in adjacency.call_args_list)
        self.assertGreater(e_rows, 0)
        self.assertGreater(t_rows, 0)
        self.assertGreater(a_rows, 0)
        self.assertEqual(scope["entity_rows_scanned"], e_rows)
        self.assertEqual(scope["triple_rows_scanned"], t_rows + a_rows)
        self.assertLessEqual(e_rows, scope["entity_row_limit"])
        self.assertLessEqual(t_rows + a_rows, scope["triple_row_limit"])
        self.assertLessEqual(scope["entities_with_endpoints_count"], scope["entity_row_limit"])
        self.assertTrue(all(call.args[0].name not in {"Semantic", "Structural", "Mixed"}
                            for call in triples.call_args_list))
        self.assertEqual([s["partition"] for s in scope["index_searches"] if s["stage"] == "hub"],
                         ["Semantic", "Structural"])
        repeated_labels = {"Expert_1", "Expert_2"}
        self.assertLessEqual(len([call for call in entities.call_args_list
                                  if call.args[0].name in repeated_labels]), 1)
        self.assertLessEqual(len([call for call in triples.call_args_list
                                  if call.args[0].name in repeated_labels]), 1)

    def test_exact_hub_name_matches_are_charged_to_the_same_budget(self):
        # Entity 21 is in Mixed. Entity 22 is only in an expert.
        with patch.object(self.index, "search_entities", wraps=self.index.search_entities) as entities:
            result = self.retriever.retrieve(entity_vector(6), 4, query_text="Which linked Ｅｎｔｉｔｙ 21 and Entity 22?")
        first_view = entities.call_args_list[0].args[0]
        self.assertEqual(first_view.name, "Mentioned entities")
        self.assertEqual(first_view.entities.tolist(), [21])
        self.assertEqual(first_view.triples.tolist(), [])
        scope = result.scope
        self.assertEqual(scope["index_searches"][0], {"stage": "mention", "partition": first_view.name,
                                                     "index": "entities", "rows": 1})
        self.assertEqual(scope["entity_rows_scanned"], sum(len(call.args[0].entities) for call in entities.call_args_list))
        self.assertLessEqual(scope["entity_rows_scanned"], scope["entity_row_limit"])
        self.assertLessEqual(scope["triple_rows_scanned"], scope["triple_row_limit"])
        self.assertIn({"entity_id": "entity_21"}, result.entity_results)
        no_exact = self.retriever.retrieve(entity_vector(6), 4, query_text="Entity 22?")
        self.assertNotIn("mention", {event["stage"] for event in no_exact.scope["index_searches"]})

    def test_two_sub_queries_have_independent_budgets_and_can_cover_over_half_together(self):
        # Pin four distinct topic groups here to test scope accounting independently of clustering.
        class TopicClusters:
            def fit(self, _vectors):
                return self

            def predict(self, vectors):
                return np.argmax(vectors, axis=1)

        with patch("models.retriever.modules.conditional_retriever.MiniBatchKMeans",
                   return_value=TopicClusters()):
            retriever = ConditionalRetriever(self.index, self.hubs, self.experts,
                                             self.settings, self.chunk_ids())
        queries = [entity_vector(6), entity_vector(10)]
        sequential = [retriever.retrieve(query, 4) for query in queries]
        with ThreadPoolExecutor(max_workers=2) as pool:
            parallel = list(pool.map(lambda query: retriever.retrieve(query, 4), queries))

        partitions = {view.name: view for hub in retriever.hubs for view in (hub.core, *hub.shards)}
        partitions.update(retriever.experts)
        joint = set()
        for result, concurrent in zip(sequential, parallel, strict=True):
            self.assertEqual(result.scope, concurrent.scope)
            self.assertEqual(result.scope["budget_unit"], "sub_query")
            self.assertGreaterEqual(result.scope["entity_rows_scanned"], 9)
            self.assertLess(result.scope["entity_scope_fraction"], 0.5)
            self.assertLess(result.scope["triple_scan_fraction"], 0.5)
            for event in result.scope["index_searches"]:
                if event["index"] == "entities":
                    joint.update(partitions[event["partition"]].entities.tolist())
        self.assertGreater(len(joint), len(self.index.entity_ids) / 2)

    def test_large_hubs_use_smaller_entity_shards(self):
        retriever = ConditionalRetriever(
            self.index, (self.nodes(0, 17), self.nodes(17, 24), set()), {},
            self.settings, self.chunk_ids(),
        )
        scope = retriever.retrieve(entity_vector(6), 4).scope
        hubs = [row["partition"] for row in scope["index_searches"] if row["stage"] == "hub"]
        self.assertTrue(any(name.startswith("Semantic/") for name in hubs))
        self.assertTrue(any(name.startswith("Structural/") for name in hubs))
        self.assertLessEqual(scope["entity_rows_scanned"], scope["entity_row_limit"])

    def test_priority_uses_existing_hits_without_changing_the_search(self):
        enabled = ConditionalRetriever(self.index, self.hubs, self.experts,
                                       replace(self.settings, graph_priority_top_k=1), self.chunk_ids())
        disabled = ConditionalRetriever(self.index, self.hubs, self.experts,
                                        replace(self.settings, graph_priority_top_k=0), self.chunk_ids())
        query = entity_vector(6)
        ranked = enabled.retrieve(query, 4)
        plain = disabled.retrieve(query, 4)
        self.assertEqual(ranked.scope, plain.scope)
        self.assertEqual(ranked.chunk_results, plain.chunk_results)
        self.assertEqual(plain.priority_chunk_ids, set())
        self.assertGreater(len(ranked.priority_chunk_ids), 0)
        self.assertLessEqual(len(ranked.priority_chunk_ids), 2)
        self.assertLessEqual(ranked.priority_chunk_ids, {row["chunk_id"] for row in ranked.chunk_results})

    def test_endpoint_admission_respects_entity_limit(self):
        graph = nx.MultiDiGraph()
        embeddings = {f"entity_{i:02d}":entity_vector(6) for i in range(10)}
        for node in embeddings:
            graph.add_node(node, label="entity", properties={"name":f"Entity {int(node[-2:])}"})
        for head in embeddings:
            for tail in embeddings:
                graph.add_edge(head, tail, relation="linked")
        index = ConditionalGraphIndex(graph, embeddings, self.encoder, None)
        retriever = ConditionalRetriever(index, (self.nodes(0, 2), self.nodes(2, 4), self.nodes(4, 10)),
                                         {}, self.settings, ())
        result = retriever.retrieve(entity_vector(6), 20)
        self.assertGreater(result.scope["triple_rows_scanned"], 0)
        self.assertLessEqual(result.scope["entities_with_endpoints_count"], 4)

    def test_triple_cache_is_reused(self):
        with tempfile.TemporaryDirectory() as directory:
            fresh = ConditionalGraphIndex(self.graph, self.embeddings, self.encoder, Path(directory))
            with patch.object(self.encoder, "encode", side_effect=AssertionError("unexpected encoding")):
                cached = ConditionalGraphIndex(self.graph, self.embeddings, self.encoder, Path(directory))
            self.assertTrue(np.array_equal(fresh.triple_vectors, cached.triple_vectors))

    def test_config_rejects_budgets_at_or_above_half(self):
        for key in ("entity_budget_pct", "triple_budget_pct"):
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, key):
                ConfigManager(overrides={"retrieval": {"conditional": {key:50}}})


if __name__ == "__main__":
    unittest.main()
