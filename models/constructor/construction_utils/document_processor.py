
import os
import time
from concurrent import futures
from typing import Any, Dict, List

from ...utils import logger
from .schema_agent import SchemaAgent
from .llm_processor_construction import LLMProcessorConstruction

class DocumentProcessor:

    def __init__(self, config, dataset_name, max_workers: int = None):
        self.config = config
        self.schema_agent = SchemaAgent(config, dataset_name)
        self.llm_processor = LLMProcessorConstruction(config)
        self.max_workers = max_workers or min(config.construction.max_workers, (os.cpu_count() or 1) + 4)

    def process_level1_level2(self, chunk: str, chunk_id: str, triple_extraction,
                            graph, dataset_name, lock):
        prompt = self.llm_processor.get_construction_prompt(chunk, dataset_name, "noagent", self.schema_agent.schema)
        llm_response = self.llm_processor.extract_with_llm(prompt)

        parsed_response = self.llm_processor.validate_and_parse_llm_response(prompt, llm_response, None)
        if not parsed_response:
            raise ValueError("Knowledge extraction returned no structured record")

        extracted_attr = parsed_response.get("attributes", {})
        extracted_triples = parsed_response.get("triples", [])
        entity_types = parsed_response.get("entity_types", {})

        attr_nodes, attr_edges = triple_extraction.process_attributes(extracted_attr, chunk_id, graph, entity_types)
        triple_nodes, triple_edges = triple_extraction.process_triples(extracted_triples, chunk_id, graph, entity_types)

        all_nodes = attr_nodes + triple_nodes
        all_edges = attr_edges + triple_edges

        with lock:
            for node_id, node_data in all_nodes:
                graph.add_node(node_id, **node_data)
            for u, v, relation in all_edges:
                graph.add_edge(u, v, relation=relation, source_chunk_ids=[chunk_id])


    def process_all_documents(self, documents: List[Dict[str, Any]], chunk_manager,
                              triple_extraction, graph, all_chunks: Dict, lock, dataset_name: str):
        pending = {}
        for document in documents:
            if not document:
                raise ValueError("Document is empty or missing")
            chunk_manager.chunk_text(document, pending, lock)
        pending = {chunk_id: text for chunk_id, text in pending.items() if chunk_id not in all_chunks}

        started = time.monotonic()
        logger.info(f"Extracting knowledge from {len(pending)} new chunks")
        with futures.ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            jobs = {
                executor.submit(self.process_level1_level2, text, chunk_id, triple_extraction,
                                graph, dataset_name, lock): chunk_id
                for chunk_id, text in pending.items()
            }
            failures = []
            for job in futures.as_completed(jobs):
                try:
                    job.result()
                except Exception as exc:
                    failures.append(jobs[job])
                    logger.error(f"Knowledge extraction failed for chunk {jobs[job]} ({type(exc).__name__})")
        if failures:
            raise RuntimeError(f"Knowledge extraction failed for {len(failures)} chunks")
        all_chunks.update(pending)
        logger.info(f"Processed {len(pending)} chunks in {time.monotonic() - started:.2f}s")
