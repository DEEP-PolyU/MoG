import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import networkx as nx
import torch

from models.retriever.modules.subgraph_retriever import SubgraphRetriever
from models.retriever.retrieval_utils.graph_data_loader import GraphDataLoader
from models.utils.embedding_identity import embedding_identity


class FakeEncoder:
    max_seq_length = 128

    def __getitem__(self, _index):
        return SimpleNamespace(auto_model=SimpleNamespace(config=SimpleNamespace(_commit_hash="test")))

    def get_sentence_embedding_dimension(self):
        return 2


class IndexCacheTests(unittest.TestCase):
    def test_warm_cache_without_triples_and_interrupted_cache_recovery(self):
        with TemporaryDirectory() as directory:
            graph = nx.MultiDiGraph()
            graph.add_node("entity_0", properties={"name": "node", "chunk id": "doc"})
            manager = SimpleNamespace(get_entity_embedding=lambda _key: torch.ones(2))

            def make_retriever():
                return SubgraphRetriever({"entity_0"}, graph, manager, None, None, cache_dir=directory)

            cold = make_retriever()
            self.assertIsNone(cold.triple_index)
            manager.get_entity_embedding = lambda _key: self.fail("Warm cache encoded the node again")
            warm = make_retriever()
            self.assertIsNone(warm.triple_index)
            warm.release_memory()
            warm.reload_indices()
            self.assertEqual(warm.entity_map, cold.entity_map)

            warm._get_cache_paths()["entity_index"].write_bytes(b"incomplete")
            manager.get_entity_embedding = lambda _key: torch.ones(2)
            recovered = make_retriever()
            self.assertEqual(recovered.entity_index.ntotal, 1)

    def test_local_encoder_content_updates_identity_without_a_new_path(self):
        with TemporaryDirectory() as directory:
            weight_file = Path(directory) / "model.safetensors"
            weight_file.write_bytes(b"version A")
            old = embedding_identity(directory, FakeEncoder())
            weight_file.write_bytes(b"version B")
            self.assertNotEqual(embedding_identity(directory, FakeEncoder()), old)

    def test_published_communities_graph_uses_the_bytes_that_were_parsed(self):
        with TemporaryDirectory() as directory:
            source = Path(directory) / "graph.json"
            config = SimpleNamespace(output=SimpleNamespace(graphs_dir=directory,
                                                             graphs_processing_dir=directory))
            group = {"member_nodes": ["entity_0"], "keywords": [], "description": "",
                     "node_id": "Shared_Semantic"}
            fact = {"start_node": {"label": "entity", "properties": {"node_id": "entity_0", "name": "X"}},
                    "end_node": {"label": "entity", "properties": {"node_id": "entity_1", "name": "Y"}},
                    "relation": "before"}
            graph_data = {"mixture_of_graph": {"communities": {"Shared_Semantic": group}},
                          "relationships": [fact]}
            source.write_text(json.dumps(graph_data), encoding="utf-8")
            loader = GraphDataLoader("demo", source, config)
            graph, metadata = loader.load()
            self.assertEqual(metadata["mixture_of_graph"]["subGraphs"]["Shared_Semantic"], group)
            self.assertEqual(graph["entity_0"]["entity_1"][0]["relation"], "before")
            old_hash = loader.sha256
            fact["relation"] = "after"
            source.write_text(json.dumps(graph_data), encoding="utf-8")
            new, _ = loader.load()
            self.assertNotEqual(old_hash, loader.sha256)
            self.assertEqual(set(new), set(graph))


if __name__ == "__main__":
    unittest.main()
