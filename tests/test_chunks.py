import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from config import ConfigManager
from models.constructor.construction_utils.chunk_manager import ChunkManager
from models.constructor.construction_utils.document_processor import DocumentProcessor
from models.constructor.mixture_of_graph_construction import MixtureOfGraphConstructor
from models.retriever.modules.results_fusion_engine import ResultsFusionEngine
from models.utils.artifacts import file_sha256
from models.utils.chunk_store import read_chunks, read_graph_chunks


class ChunkTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.directory = Path(temp.name)

    def test_stable_ids_and_legacy_multiline_read(self):
        config = SimpleNamespace(output=SimpleNamespace(chunks_dir=str(self.directory)))
        store = ChunkManager(config, "demo", ["demo"])
        old_path = self.directory / "demo.txt"
        old_path.write_text("id: old\tChunk: Line one\n\nLine two\n"
                            "id: tail\tChunk: Last\n", encoding="utf-8")
        self.assertEqual(read_chunks(old_path), {"old": "Line one\n\nLine two", "tail": "Last"})

        sample = {"idx": 3, "title": "Example", "text": "Line one\n\nLine two\tend"}
        self.assertEqual(store.chunk_text(sample, store.all_chunks, Lock()),
                         store.chunk_text(dict(sample), store.all_chunks, Lock()))
        store.chunk_text({**sample, "idx": 4}, store.all_chunks, Lock())
        self.assertEqual(len(store.all_chunks), 2)
        store.save_chunks_to_file()
        self.assertEqual(read_graph_chunks(self.directory, "demo", {})[0], old_path)
        meta = {"chunk_store_sha256": file_sha256(store.chunks_file)}
        self.assertEqual(read_graph_chunks(self.directory, "demo", meta)[1], store.all_chunks)

        store.all_chunks.clear()
        store.chunk_text(sample, store.all_chunks, Lock())
        store.save_chunks_to_file()
        self.assertEqual(len(read_chunks(store.chunks_file)), 1)
        self.assertEqual(read_chunks(old_path)["tail"], "Last")
        with self.assertRaisesRegex(ValueError, "does not match"):
            read_graph_chunks(self.directory, "demo", meta)

    def test_invalid_extraction_does_not_publish_artifacts(self):
        config = ConfigManager(construction_mode="KGPreprocess", overrides={
            "output": {"base_dir": str(self.directory)},
        })
        corpus = self.directory / "empty_extraction.json"
        corpus.write_text('[{"idx": 1, "text": "A document"}]', encoding="utf-8")
        builder = MixtureOfGraphConstructor("demo", config, "KGPreprocess")
        with patch("models.constructor.construction_utils.llm_processor_construction.LLMCompletionCall",
                   return_value=SimpleNamespace(call_api=lambda _prompt: "[]")):
            with self.assertRaisesRegex(RuntimeError, "failed"):
                builder.build_preprocessed_knowledge_graph(corpus)
        self.assertFalse(builder.chunk_manager.chunks_file.exists())
        self.assertFalse(Path(builder.graph_IO.preprocessing_graph_path).exists())

    def test_fusion_deduplicates_before_truncation(self):
        engine = ResultsFusionEngine.__new__(ResultsFusionEngine)
        scores = {"a": 0.94, "copy": 0.99, "b": 0.90}
        engine.chunk_embedding_manager = SimpleNamespace(
            get_chunk_embedding=lambda _key: True,
            batch_chunk_similarity=lambda **_kwargs: scores,
        )
        stored = {"a": "same passage", "copy": "same passage", "b": "other passage"}
        candidates = {"expert": [{"chunk_id": key} for key in stored]}
        chunks, _, _, _ = engine.fuse_results({}, candidates, None, stored, final_top_k=2)
        self.assertEqual(chunks, ["copy", "b"])
        self.assertEqual(len(stored), 3)

    def test_graph_priority_applies_to_text_aliases_and_fills_by_similarity(self):
        engine = ResultsFusionEngine.__new__(ResultsFusionEngine)
        scores = {"alias": 0.40, "copy": 0.70, "linked": 0.80, "dense": 0.95, "tail": 0.85}
        engine.chunk_embedding_manager = SimpleNamespace(
            get_chunk_embedding=lambda _key: True,
            batch_chunk_similarity=lambda **_kwargs: scores,
        )
        texts = {"alias": "same passage", "copy": "same passage", "linked": "related passage",
                 "dense": "dense match", "tail": "another dense match"}
        candidates = {"conditional": [{"chunk_id": key} for key in texts]}
        prioritized, _, _, _ = engine.fuse_results(
            {}, candidates, None, texts, final_top_k=3, priority_chunk_ids={"alias", "linked"},
        )
        ordinary, _, _, _ = engine.fuse_results({}, candidates, None, texts, final_top_k=3)
        self.assertEqual(prioritized, ["linked", "copy", "dense"])
        self.assertEqual(ordinary, ["dense", "tail", "linked"])

    def test_batch_resume_keeps_chunk_ids_text_and_existing_nodes(self):
        corpus = self.directory / "corpus.json"
        corpus.write_text(json.dumps([
            {"idx": 1, "text": "Alpha first\nsecond line"},
            {"idx": 2, "text": "Beta second"},
        ]), encoding="utf-8")
        config = ConfigManager(construction_mode="KGPreprocess", overrides={
            "output": {"base_dir": str(self.directory)},
            "construction": {"use_batch_processing": True, "batch_size": 2},
        })
        client = SimpleNamespace(llm_model="test", openai_provider="test", llm_base_url=None)
        seen = []
        fail = True

        def extract(_processor, chunk, chunk_id, triple_extraction, graph, _dataset, _lock):
            first = chunk.startswith("Alpha")
            seen.append(first)
            if fail and not first:
                raise RuntimeError("Simulated interruption")
            prefix = "Alpha" if first else "Beta"
            nodes, edges = triple_extraction.process_triples(
                [[prefix, "links", prefix + " target"]], chunk_id, graph,
            )
            graph.add_nodes_from(nodes)
            for head, tail, relation in edges:
                graph.add_edge(head, tail, relation=relation)

        with patch.object(DocumentProcessor, "process_level1_level2", extract), patch(
            "models.constructor.construction_utils.llm_processor_construction.LLMCompletionCall",
            return_value=client,
        ):
            with self.assertRaisesRegex(RuntimeError, "failed"):
                MixtureOfGraphConstructor("demo", config, "KGPreprocess").build_preprocessed_knowledge_graph(corpus)
            fail = False
            builder = MixtureOfGraphConstructor("demo", config, "KGPreprocess")
            builder.build_preprocessed_knowledge_graph(corpus)
        graph = builder.graph_IO.load_preprocessed_graph()
        self.assertEqual(seen, [True, False, False])
        self.assertEqual(graph.number_of_nodes(), 4)
        self.assertEqual(graph.number_of_edges(), 2)
        _, chunks, _ = read_graph_chunks(config.output.chunks_dir, "demo", graph.graph["metadata"])
        self.assertCountEqual(chunks.values(), ["Alpha first\nsecond line", "Beta second"])


if __name__ == "__main__":
    unittest.main()
