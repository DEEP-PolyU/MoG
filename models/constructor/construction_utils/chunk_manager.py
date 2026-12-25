from pathlib import Path

import tiktoken

from ...utils import logger
from ...utils.artifacts import json_sha256
from ...utils.chunk_store import write_chunks


class ChunkManager:
    def __init__(self, config, dataset_name, datasets_no_chunk):
        self.dataset_name = dataset_name
        self.datasets_no_chunk = datasets_no_chunk
        self.chunks_file = Path(config.output.chunks_dir) / f"{dataset_name}.jsonl"
        self.all_chunks = {}

    def chunk_text(self, document, all_chunks, lock):
        if isinstance(document, dict) and self.dataset_name in self.datasets_no_chunk:
            text = f"{document.get('title', '')} {document.get('text', '')}".strip()
        else:
            text = str(document)

        source = None
        if isinstance(document, dict):
            source = next((document[key] for key in ("doc_id", "document_id", "id", "idx")
                           if document.get(key) is not None), None)
        chunk_id = "chunk_" + json_sha256([self.dataset_name, source, text])
        chunks = {chunk_id: text}
        with lock:
            all_chunks.update(chunks)
        return [text], chunks

    def clean_text(self, text):
        if not text:
            return "[EMPTY_TEXT]"
        safe_chars = set(" .:,!?()-+=")
        cleaned = "".join(
            char for char in text
            if char.isalnum() or char.isspace() or char in safe_chars
        ).strip()
        return cleaned or "[EMPTY_AFTER_CLEANING]"

    def calculate_tokens(self, text):
        encoding = tiktoken.get_encoding("cl100k_base")
        return len(encoding.encode(text))

    def save_chunks_to_file(self):
        write_chunks(self.chunks_file, self.all_chunks)
        logger.info(f"Saved {len(self.all_chunks)} chunks to {self.chunks_file}")
