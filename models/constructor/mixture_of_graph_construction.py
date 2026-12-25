import os
from pathlib import Path
import threading
import time

import json_repair
import networkx as nx

from models.utils.artifacts import file_sha256, json_sha256, source_version
from models.utils.chunk_store import read_graph_chunks
from models.utils.logger import logger
from .construction_utils import (
    CheckpointManager, ChunkManager, DocumentProcessor, ExperimentManager, GraphIOUtils,
    TripleExtractionUtils,
)
from .modules import MixtureOfGraphHubExpertDetector


class MixtureOfGraphConstructor:
    def __init__(self, dataset_name, config, construction_mode="MoGBuild"):
        self.config = config
        self.dataset_name = dataset_name
        self.construction_mode = construction_mode
        self.graphs_dir = config.output.graphs_dir
        self.graph = nx.MultiDiGraph()
        self.node_counter = 0
        self.entity_to_id = {}
        self.attribute_to_id = {}
        self.lock = threading.Lock()
        self.all_chunks = {}
        self.chunk_id2text = {}
        self.chunk_digest = None

        self.chunk_manager = ChunkManager(config, dataset_name, config.construction.datasets_no_chunk)
        self.graph_IO = GraphIOUtils(dataset_name, config)
        self.experiment_manager = ExperimentManager(dataset_name, config)
        self.triple_extraction = TripleExtractionUtils(self)

    def mog_subGraph_detection(self, name=""):
        started = time.monotonic()
        detector = MixtureOfGraphHubExpertDetector(
            self.config, self.dataset_name, self.chunk_id2text,
            self.graph_IO.preprocessing_graph_path, self.chunk_digest,
        )
        detector._run_mixture_of_graph_algorithm(self.graph, self.construction_mode)
        elapsed = time.monotonic() - started
        self.experiment_manager.save_mog_metadata(self.graph, elapsed)
        filename = f"{self.dataset_name}_{name}.json" if name else f"{self.dataset_name}.json"
        graph_path = os.path.join(self.graphs_dir, filename)
        self.graph_IO.save_graph_to_json(self.graph, graph_path)
        logger.info(f"Saved {self.graph.number_of_nodes()} nodes and {self.graph.number_of_edges()} edges "
                    f"to {graph_path} in {elapsed:.2f}s")

    def _save_preprocessed_graph(self, started):
        self.chunk_manager.all_chunks = self.all_chunks
        self.chunk_manager.save_chunks_to_file()
        self.graph.graph["chunk_store_sha256"] = file_sha256(self.chunk_manager.chunks_file)
        self.document_processor.schema_agent.save_schema()
        self.graph_IO.save_preprocessing_graph(self.graph, started)

    def _extract_documents(self, documents):
        self.document_processor.process_all_documents(
            documents, self.chunk_manager, self.triple_extraction,
            self.graph, self.all_chunks, self.lock, self.dataset_name,
        )

    def preprocess_graph(self, documents):
        started = time.time()
        self._extract_documents(documents)
        self._save_preprocessed_graph(started)

    def _checkpoint_key(self, documents, batch_size):
        model = self.document_processor.llm_processor.llm_client
        return json_sha256({
            "documents": documents,
            "batch_size": batch_size,
            "schema": self.document_processor.schema_agent.schema,
            "construction": self.config.to_dict()["construction"],
            "prompts": self.config.prompts.get("construction", {}),
            "code": source_version(Path(__file__).resolve().parents[2]),
            "model": model.llm_model,
            "provider": model.openai_provider,
            "endpoint": model.llm_base_url,
        })

    def _restore_extraction_state(self):
        last_index = -1
        for node_id, data in self.graph.nodes(data=True):
            properties = data["properties"]
            key = f"{properties['name']}-{properties['chunk id']}"
            mapping = self.entity_to_id if data["label"] == "entity" else self.attribute_to_id
            mapping[key] = node_id
            last_index = max(last_index, int(node_id.rsplit("_", 1)[1]))
        self.node_counter = last_index + 1

    def preprocess_graph_with_batches(self, documents, num_batches=10):
        if num_batches <= 0:
            raise ValueError("num_batches must be positive")

        started = time.time()
        batch_size = (len(documents) + num_batches - 1) // num_batches
        offsets = list(range(0, len(documents), batch_size))
        checkpoints = CheckpointManager(
            self.config, self.dataset_name, build_key=self._checkpoint_key(documents, batch_size),
        )
        can_resume, progress = checkpoints.check_resume_capability()
        if can_resume and progress["current_batch"]:
            self.graph, self.all_chunks, _ = checkpoints.load_checkpoint(progress["current_batch"] - 1, self.graph_IO)
            self._restore_extraction_state()
        if not can_resume:
            progress = {"status": "in_progress", "current_batch": 0, "total_batches": len(offsets),
                        "completed_batches": []}

        for batch_index in range(progress["current_batch"], len(offsets)):
            first = offsets[batch_index]
            batch_documents = documents[first:first + batch_size]
            logger.info(f"Processing build batch {batch_index + 1}/{len(offsets)}")
            batch_started = time.monotonic()
            self._extract_documents(batch_documents)
            checkpoints.save_checkpoint(
                batch_index, self.graph, self.all_chunks,
                {"start_idx": first, "end_idx": first + len(batch_documents),
                 "documents_count": len(batch_documents), "processing_time": time.monotonic() - batch_started},
                self.graph_IO,
            )
            progress["current_batch"] = batch_index + 1
            progress["completed_batches"].append(batch_index)
            checkpoints.save_progress(progress)
            checkpoints.cleanup_old_checkpoints(keep_last_n=5)

        self._save_preprocessed_graph(started)
        progress["status"] = "completed"
        checkpoints.save_progress(progress)

    def build_preprocessed_knowledge_graph(self, corpus):
        if "MoGBuild" in self.construction_mode:
            self.graph = self.graph_IO.load_preprocessed_graph()
            chunk_file, self.chunk_id2text, self.chunk_digest = read_graph_chunks(
                self.config.output.chunks_dir, self.dataset_name, self.graph.graph.get("metadata", {}),
            )
            logger.info(f"Loaded {len(self.chunk_id2text)} passages from {chunk_file}")
            return

        with open(corpus, encoding="utf-8") as stream:
            documents = json_repair.load(stream)
        if not isinstance(documents, list) or not documents:
            raise ValueError(f"Expected a nonempty JSON document list in {corpus}")

        self.document_processor = DocumentProcessor(self.config, self.dataset_name)
        self.graph = nx.MultiDiGraph()
        self.all_chunks.clear()
        self.entity_to_id.clear()
        self.attribute_to_id.clear()
        self.node_counter = 0
        if self.config.construction.use_batch_processing:
            self.preprocess_graph_with_batches(documents, num_batches=self.config.construction.batch_size)
        else:
            self.preprocess_graph(documents)
