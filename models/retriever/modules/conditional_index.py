"""Shared vector storage for exact searches within the selected graph partitions."""
from dataclasses import dataclass
from pathlib import Path

from filelock import FileLock
import numpy as np

from ...utils import logger
from ...utils.artifacts import atomic_writer
from ...utils.provenance import node_source_chunks


def row_bits(rows, size):
    mask = np.zeros(size, dtype=np.bool_)
    mask[rows] = True
    return int.from_bytes(np.packbits(mask, bitorder="little").tobytes(), "little")


def unit_vectors(vectors):
    norms = np.linalg.norm(vectors, axis=-1, keepdims=True)
    return vectors / np.maximum(norms, 1e-12)


def _display_name(name):
    if isinstance(name, dict):
        return ", ".join(f"{key}: {value}" for key, value in sorted(name.items()))
    return str(name)


@dataclass(frozen=True)
class GraphPartition:
    name: str
    entities: np.ndarray
    triples: np.ndarray
    entity_bits: int
    triple_bits: int


class ConditionalGraphIndex:
    def __init__(self, graph, entity_embeddings, encoder, cache_dir, *, batch_size=32):
        self.encoder = encoder
        self.batch_size = batch_size
        self.dimension = encoder.get_sentence_embedding_dimension()
        self.entity_ids = tuple(sorted(node for node, data in graph.nodes(data=True)
                                       if data.get("label") == "entity"))
        self.entity_rows = {node: row for row, node in enumerate(self.entity_ids)}
        self.node_names = {
            node: _display_name(data.get("properties", {}).get("name", node))
            for node, data in graph.nodes(data=True)
        }
        self.node_sources = {
            node: tuple(node_source_chunks(data.get("properties", {})))
            for node, data in graph.nodes(data=True)
        }

        sources = {}
        for head, tail, edge in graph.edges(data=True):
            if head in self.entity_rows:
                key = (head, str(edge.get("relation", "related_to")), tail)
                sources.setdefault(key, set()).update(edge.get("source_chunk_ids", ()))
        self.triple_keys = tuple(sorted(sources))
        self.triple_sources = tuple(
            tuple(sorted(sources[key])) if sources[key] else
            tuple(dict.fromkeys((*self.node_sources[key[0]], *self.node_sources[key[2]])))
            for key in self.triple_keys
        )
        del sources
        outgoing = [[] for _ in self.entity_ids]
        # Keep numeric endpoints without allocating a full entity-size bitmap for each fact.
        heads, tails = [], []
        for row, (head, _, tail) in enumerate(self.triple_keys):
            head_row = self.entity_rows[head]
            outgoing[head_row].append(row)
            heads.append(head_row)
            tails.append(self.entity_rows.get(tail, -1))
        self.triple_heads = np.asarray(heads, dtype=np.int32)
        self.triple_tails = np.asarray(tails, dtype=np.int32)
        self.outgoing = tuple(np.asarray(rows, dtype=np.int32) for rows in outgoing)

        matrix = np.empty((len(self.entity_ids), self.dimension), dtype=np.float32)
        missing = []
        for row, node in enumerate(self.entity_ids):
            vector = entity_embeddings.get(node)
            if vector is None:
                missing.append(row)
            else:
                if hasattr(vector, "detach"):
                    vector = vector.detach().cpu().numpy()
                matrix[row] = vector
        if missing:
            short_names = [self.node_names[self.entity_ids[row]] for row in missing]
            matrix[missing] = self._encode(short_names)
        self.entity_vectors = unit_vectors(matrix)
        self.triple_vectors = self._load_or_encode_triples(cache_dir)

    def _encode(self, texts):
        return np.asarray(self.encoder.encode(texts, batch_size=self.batch_size,
                                              normalize_embeddings=True, show_progress_bar=False),
                          dtype=np.float32)

    def display_triple(self, row):
        head, relation, tail = self.triple_keys[row]
        return self.node_names[head], relation, self.node_names[tail]

    def _fill_triple_vectors(self, matrix):
        for start in range(0, len(self.triple_keys), 512):
            stop = min(start + 512, len(self.triple_keys))
            texts = [" ".join(self.display_triple(row)) for row in range(start, stop)]
            matrix[start:stop] = self._encode(texts)

    def _load_or_encode_triples(self, cache_dir):
        shape = (len(self.triple_keys), self.dimension)
        if not self.triple_keys:
            return np.empty(shape, dtype=np.float32)
        if cache_dir is None:
            matrix = np.empty(shape, dtype=np.float32)
            self._fill_triple_vectors(matrix)
            return matrix

        path = Path(cache_dir) / "conditional_triples_v1.npy"
        path.parent.mkdir(parents=True, exist_ok=True)
        with FileLock(str(path) + ".lock"):
            if path.is_file():
                try:
                    matrix = np.load(path, mmap_mode="r", allow_pickle=False)
                    if matrix.shape == shape and matrix.dtype == np.float32:
                        return matrix
                except (OSError, ValueError) as exc:
                    logger.warning(f"Rebuilding the conditional triple cache ({exc})")
            logger.info(f"Encoding {shape[0]} distinct triples for conditional retrieval")
            with atomic_writer(path, "wb") as stream:
                matrix = np.lib.format.open_memmap(stream.name, mode="w+", dtype=np.float32, shape=shape)
                self._fill_triple_vectors(matrix)
                matrix.flush()
                del matrix
            return np.load(path, mmap_mode="r", allow_pickle=False)

    def partition(self, name, members):
        rows = np.array(sorted(self.entity_rows[node] for node in set(members)
                               if node in self.entity_rows), dtype=np.int32)
        return self.partition_by_rows(name, rows)

    def partition_by_rows(self, name, rows):
        triples = np.flatnonzero(np.isin(self.triple_heads, rows, kind="table")).astype(np.int32)
        return GraphPartition(name, rows, triples, row_bits(rows, len(self.entity_ids)),
                              row_bits(triples, len(self.triple_keys)))

    @staticmethod
    def _search(vectors, rows, query, top_k):
        if not len(rows) or top_k <= 0:
            return []
        scores = vectors[rows] @ query
        if top_k < len(rows):
            threshold = np.partition(scores, len(rows) - top_k)[-top_k]
            better = np.flatnonzero(scores > threshold)
            ties = np.flatnonzero(scores == threshold)[:top_k - len(better)]
            selected = np.concatenate((better, ties))
        else:
            selected = np.arange(len(rows))
        ranked = selected[np.lexsort((rows[selected], -scores[selected]))]
        return [(int(rows[index]), float(scores[index])) for index in ranked]

    def search_entities(self, partition, query, top_k):
        return self._search(self.entity_vectors, partition.entities, query, top_k)

    def search_triples(self, partition, query, top_k):
        return self._search(self.triple_vectors, partition.triples, query, top_k)

    def score_adjacent(self, rows, query):
        return self.triple_vectors[rows] @ query
