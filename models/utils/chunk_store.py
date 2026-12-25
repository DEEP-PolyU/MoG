"""Read published text caches and write unambiguous chunk records."""
from io import TextIOWrapper
import json
from pathlib import Path

from .artifacts import atomic_writer, stream_sha256


def resolve_chunk_file(directory, dataset, prefer_legacy=False):
    path = Path(directory) / f"{dataset}.jsonl"
    legacy = path.with_suffix(".txt")
    if legacy.is_file() and (prefer_legacy or not path.is_file()):
        return legacy
    return path


def read_graph_chunks(directory, dataset, metadata):
    expected = metadata.get("chunk_store_sha256")
    path = resolve_chunk_file(directory, dataset, prefer_legacy=expected is None)
    with path.open("rb") as binary:
        checksum = stream_sha256(binary)
        if expected is not None and checksum != expected:
            raise ValueError(f"Chunk store {path} does not match the graph version")
        binary.seek(0)
        with TextIOWrapper(binary, encoding="utf-8") as stream:
            return path, _read_chunks(stream, path), checksum


def _legacy_records(stream):
    chunk_id = None
    lines = []
    for line in stream:
        header, tab, content = line.partition("\t")
        if tab and header.startswith("id: ") and content.startswith("Chunk: "):
            if chunk_id is not None:
                yield chunk_id, "".join(lines).removesuffix("\n")
            chunk_id = header.removeprefix("id: ")
            lines = [content.removeprefix("Chunk: ")]
        elif chunk_id is not None:
            lines.append(line)
        elif line.strip():
            raise ValueError("Unexpected text before the first chunk header")
    if chunk_id is not None:
        yield chunk_id, "".join(lines).removesuffix("\n")


def _json_records(stream):
    for line in stream:
        if line.strip():
            record = json.loads(line)
            yield record["id"], record["text"]


def read_chunks(path):
    path = Path(path)
    with path.open(encoding="utf-8") as stream:
        return _read_chunks(stream, path)


def _read_chunks(stream, path):
    chunks = {}
    records = _json_records(stream) if path.suffix == ".jsonl" else _legacy_records(stream)
    for chunk_id, text in records:
        if not isinstance(chunk_id, str) or not chunk_id or not isinstance(text, str):
            raise ValueError(f"Invalid chunk record in {path}")
        if chunk_id in chunks and chunks[chunk_id] != text:
            raise ValueError(f"Conflicting text for chunk {chunk_id} in {path}")
        chunks[chunk_id] = text
    return chunks


def write_chunks(path, chunks):
    with atomic_writer(path) as stream:
        for chunk_id, text in sorted(chunks.items()):
            record = {"id": chunk_id, "text": text}
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")
