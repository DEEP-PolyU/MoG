from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import networkx as nx
import numpy as np
import torch

from models.constructor.construction_utils.graph_IO_utils import GraphIOUtils
from models.retriever.modules.subgraph_retriever import SubgraphRetriever


class GraphProvenanceTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.directory = Path(temp.name)
        config = SimpleNamespace(output=SimpleNamespace(
            graphs_dir=self.directory, graphs_processing_dir=self.directory,
        ))
        self.io = GraphIOUtils("demo", config)

    def test_same_name_entities_keep_distinct_facts_and_their_sources(self):
        raw = nx.MultiDiGraph()
        for chunk_id, predicate in (("d1", "designed"), ("d2", "maintains"), ("d3", "designed")):
            for name, schema_type in (("Person", "person"), ("Project", "work")):
                raw.add_node(f"{name} {chunk_id}", level=2, label="entity", properties={
                    "name": name, "schema_type": schema_type, "chunk id": chunk_id,
                })
            raw.add_edge(f"Person {chunk_id}", f"Project {chunk_id}", relation=predicate,
                         source_chunk_ids=[chunk_id])

        raw.add_node("Project as an attribute", level=1, label="attribute",
                     properties={"name": "Project", "chunk id": "d3"})
        raw.add_edge("Person d3", "Project as an attribute", relation="has_attribute",
                     source_chunk_ids=["d3"])
        graph, mapping = self.io.assign_unique_node_ids(raw)
        self.assertEqual(mapping["Person d1"], mapping["Person d3"])
        self.assertNotEqual(mapping["Project d3"], mapping["Project as an attribute"])
        self.assertEqual(graph.number_of_nodes(), 3)
        self.assertEqual(graph.number_of_edges(), 3)

        graph_path = self.directory / "graph.json"
        self.io.save_graph_to_json(graph, graph_path)
        restored = self.io.load_graph_from_json(graph_path)
        person, project = mapping["Person d1"], mapping["Project d1"]
        self.assertEqual(restored.nodes[person]["properties"]["source_chunk_ids"], ["d1", "d2", "d3"])
        self.assertEqual(restored.nodes[person]["properties"]["node_id"], person)

        facts = {edge["relation"]: edge["source_chunk_ids"]
                 for edge in restored.get_edge_data(person, project).values()}
        self.assertEqual(facts, {"designed": ["d1", "d3"], "maintains": ["d2"]})

        encoder = SimpleNamespace(encode=lambda texts, **_kwargs: np.ones((len(texts), 2), dtype=np.float32))
        retriever = SubgraphRetriever({person, project}, restored,
                                      SimpleNamespace(get_entity_embedding=lambda _key: torch.ones(2)),
                                      None, encoder)
        entities, chunks = retriever.retrieve_full_pipeline(
            "Project", torch.ones(2), config_overrides={"search_top_k": 20},
        )
        facts = {hit["triple"][1]: hit["source_chunk_ids"] for hit in entities
                 if hit.get("triple")}
        self.assertEqual(facts["designed"], ["d1", "d3"])
        self.assertEqual(facts["maintains"], ["d2"])
        self.assertEqual({row["chunk_id"] for row in chunks}, {"d1", "d2", "d3"})

    def test_empty_partition_and_missing_triple_index_return_two_lists(self):
        retriever = SubgraphRetriever(set(), nx.MultiDiGraph(), None, None, None)
        self.assertEqual(retriever.retrieve_full_pipeline("", torch.ones(2),
                         config_overrides={"search_top_k": 20}), ([], []))


if __name__ == "__main__":
    unittest.main()
