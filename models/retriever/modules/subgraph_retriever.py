
import os
import gc
import numpy as np
import torch
import faiss
from typing import List, Dict, Set, Any, Optional, Tuple
import concurrent.futures
from pympler import asizeof

from ...utils import logger
from ...utils.provenance import node_source_chunks
from ..faiss_embedding import FAISSUtils


class SubgraphRetriever:
    def __init__(
        self,
        subgraph_nodes: Set[str],
        full_graph,
        entity_embedding_manager,
        chunk_embedding_manager,
        qa_encoder,
        subgraph_name: str = "subgraph",
        cache_dir: Optional[str] = None,
        config=None
    ):
        self.qa_encoder = qa_encoder
        self.subgraph_nodes = set(subgraph_nodes)
        self.graph = full_graph
        self.entity_embedding_manager = entity_embedding_manager
        self.chunk_embedding_manager = chunk_embedding_manager
        self.subgraph_name = subgraph_name
        self.config = config

        self.cache_dir = cache_dir
        if self.cache_dir:
            os.makedirs(self.cache_dir, exist_ok=True)

        self.entity_index = None
        self.entity_map = {}
        self.triple_index = None
        self.chunk_index = None
        self.triple_map = {}
        self.triple_embeddings = None
        self.entity2idx_map = {}
        self.triple2idx_map = {}
        self.cache_metadata = {
            'subgraph_nodes_hash': self._compute_nodes_hash(),
            'node_count': len(self.subgraph_nodes)
        }
        logger.info(f"🔧 Initializing SubgraphRetriever for '{subgraph_name}'")
        logger.info(f"   - Subgraph nodes: {len(self.subgraph_nodes)}")
        if self.cache_dir:
            logger.info(f"   - Cache directory: {self.cache_dir}")

        if self.subgraph_nodes and not self._load_faiss_indices_from_cache():
            self._build_entity_faiss_index()
            logger.info(f"✅ Entity faiss built successfully for '{self.subgraph_name}'")
            self._build_triple_faiss_index()
            logger.info(f"✅ Triple faiss built successfully for '{self.subgraph_name}'")
            if self.cache_dir:
                self._save_faiss_indices_to_cache()
                logger.info(f"✅ Cache saved successfully for '{self.subgraph_name}'")
        size_gb = asizeof.asizeof(self.entity_index) / (1024 ** 3)
        logger.info(f"✅ SubgraphRetriever '{subgraph_name}' initialized")

    def _build_entity_faiss_index(self):
        logger.info(f"🔨 Building entity FAISS index for '{self.subgraph_name}'...")

        subgraph_embeddings = []
        subgraph_entity_map = {}

        idx = 0
        for entity_id in self.subgraph_nodes:
            embedding = self.entity_embedding_manager.get_entity_embedding(entity_id)
            if embedding is not None:
                subgraph_embeddings.append(embedding.cpu().numpy())
                subgraph_entity_map[idx] = entity_id
                self.entity2idx_map[entity_id] = idx
                idx += 1

        if not subgraph_embeddings:
            raise ValueError(
                f"No entity embeddings found for subgraph '{self.subgraph_name}'. "
                f"Subgraph has {len(self.subgraph_nodes)} nodes but none have embeddings. "
                f"Please check entity_embedding_manager initialization."
            )

        embeddings_matrix = np.array(subgraph_embeddings).astype('float32')
        self.entity_index = FAISSUtils.build_faiss_index(
            embeddings=embeddings_matrix,
            index_type="flat_ip",
            normalize=True,
            use_gpu=True
        )


        self.entity_map = subgraph_entity_map

        logger.info(f"✅ Built entity FAISS index: {len(subgraph_entity_map)} entities")

    def stringify(self,item):
        if isinstance(item, dict):
            pairs = [f"{k}: {v}" for k, v in sorted(item.items())]
            return ', '.join(pairs)
        return str(item)


    def _build_triple_faiss_index(self):
        logger.info(f"🔨 Building triple FAISS index for '{self.subgraph_name}'...")

        subgraph_triples = []
        subgraph_triple_map = {}

        idx = 0
        for u, v, data in self.graph.edges(data=True):
            if u not in self.subgraph_nodes:
                continue

            relation = data.get('relation', '')
            u_name = self.stringify(self.graph.nodes[u]['properties']['name'])
            v_name = self.stringify(self.graph.nodes[v]['properties']['name'])
            triple_text = f"{u_name} {relation} {v_name}"

            subgraph_triples.append(triple_text)
            subgraph_triple_map[idx] = (u, v, relation)
            self.triple2idx_map[(u_name, relation, v_name)] = idx
            idx += 1

        if not subgraph_triples:
            logger.debug(f"No internal edges found in '{self.subgraph_name}' "
                        f"({len(self.subgraph_nodes)} nodes). Triple retrieval will be skipped.")
            self.triple_index = None
            self.triple_map = {}
            return

        logger.info(f"   Computing embeddings for {len(subgraph_triples)} triples...")
        self.triple_embeddings = self.qa_encoder.encode(
            subgraph_triples,
            convert_to_tensor=False,
            show_progress_bar=False
        )

        self.triple_index = FAISSUtils.build_faiss_index(
            embeddings=self.triple_embeddings,
            index_type="flat_ip",
            normalize=True,
            use_gpu=True
        )

        self.triple_map = subgraph_triple_map

        logger.info(f"✅ Built triple FAISS index: {len(subgraph_triple_map)} triples")



    def compute_query_triple_similarity_by_tuple(self, query_embedding, triple_tuple):
        index = self.triple2idx_map.get(triple_tuple)
        if index is None or self.triple_embeddings is None:
            return 0.0
        if isinstance(query_embedding, torch.Tensor):
            query_embedding = query_embedding.detach().cpu().numpy()
        triple_embedding = self.triple_embeddings[index]
        query = query_embedding / (np.linalg.norm(query_embedding) + 1e-8)
        triple = triple_embedding / (np.linalg.norm(triple_embedding) + 1e-8)
        return float(np.dot(query, triple))

    @staticmethod
    def _record_hit(entities, chunks, entity_id, name, sources, path, **details):
        hit = {"entity_id": entity_id, "entity_name": name, "retrieval_path": path,
               "source_phase": "unknown", **details}
        if sources:
            hit["chunk_id"] = sources[0]
            hit["source_chunk_ids"] = list(sources)
        entities.append(hit)
        for chunk_id in sources:
            chunks.append({"chunk_id": chunk_id, "retrieval_path": path, "source_phase": "unknown"})

    def retrieve_entities_by_faiss(self, query_embedding, search_top_k=50, retrieval_mode=""):
        if self.entity_index is None:
            if not self.subgraph_nodes:
                return [], []
            raise RuntimeError(f"No entity index for {self.subgraph_name}")
        query = query_embedding.detach().cpu().numpy().reshape(1, -1).astype("float32")
        faiss.normalize_L2(query)
        scores, indices = FAISSUtils.search(self.entity_index, query, top_k=min(search_top_k, len(self.entity_map)))

        entity_results, chunk_results = [], []
        for score, index in zip(scores, indices):
            if index < 0:
                continue
            entity_id = self.entity_map[int(index)]
            properties = self.graph.nodes[entity_id]["properties"]
            name = self.stringify(properties.get("name", ""))
            self._record_hit(entity_results, chunk_results, entity_id, name, node_source_chunks(properties),
                             "entity_faiss", entity_similarity=float(score))
            for _, neighbor, edge in self.graph.out_edges(entity_id, data=True):
                neighbor_props = self.graph.nodes[neighbor]["properties"]
                neighbor_name = self.stringify(neighbor_props.get("name", ""))
                sources = edge.get("source_chunk_ids") or node_source_chunks(neighbor_props)
                triple = (name, edge["relation"], neighbor_name)
                similarity = self.compute_query_triple_similarity_by_tuple(query[0], triple)
                self._record_hit(entity_results, chunk_results, neighbor, neighbor_name, sources,
                                 "entity_one_hop_expand", triple=triple, triple_similarity=similarity)
        return entity_results, chunk_results

    def retrieve_entities_by_triple_faiss(self, query_embedding, search_top_k=30):
        if self.triple_index is None:
            return [], []
        query = query_embedding.detach().cpu().numpy().reshape(1, -1).astype("float32")
        faiss.normalize_L2(query)
        scores, indices = FAISSUtils.search(self.triple_index, query, top_k=min(search_top_k, len(self.triple_map)))

        entity_results, chunk_results = [], []
        for score, index in zip(scores, indices):
            if index < 0:
                continue
            head, tail, relation = self.triple_map[int(index)]
            endpoints = {node: self.graph.nodes[node]["properties"] for node in (head, tail)}
            names = {node: self.stringify(prop.get("name", "")) for node, prop in endpoints.items()}
            triple = (names[head], relation, names[tail])
            sources = sorted({
                chunk_id
                for edge in self.graph.get_edge_data(head, tail).values()
                if edge["relation"] == relation
                for chunk_id in edge.get("source_chunk_ids", ())
            })
            for entity_id, properties in endpoints.items():
                self._record_hit(entity_results, chunk_results, entity_id, names[entity_id],
                                 sources or node_source_chunks(properties), "triple_faiss",
                                 triple=triple, triple_similarity=float(score))
        return entity_results, chunk_results

    def _get_node_props_string(self, node_id: str) -> str:
        node_data = self.graph.nodes.get(node_id, {})
        name = node_data.get('properties', {}).get('name', node_id)
        description = node_data.get('properties', {}).get('description', '')
        return f"{name} [{description}]" if description else str(name)


    def retrieve_full_pipeline(
        self,
        query_text,
        query_embedding: torch.Tensor,
        phase: str = 'unknown',
        config_overrides: Optional[Dict] = None,
        retrieval_mode = ""
    ) -> (List[Dict], List[Dict]):

        return self.retrieve_entityTriple_pipelines(
            query_embedding=query_embedding,
            phase=phase,
            config_overrides=config_overrides
        )

    def retrieve_entityTriple_pipelines(
        self,
        query_embedding: torch.Tensor,
        phase: str = 'unknown',
        config_overrides: Optional[Dict] = None
    ) -> (List[Dict], List[Dict]):
        logger.info(f"🚀 [{self.subgraph_name}] Starting full pipeline retrieval for phase='{phase}'")

        with concurrent.futures.ThreadPoolExecutor(max_workers=3) as executor:
            future_path1 = executor.submit(
                self.retrieve_entities_by_faiss,
                query_embedding,
                search_top_k=config_overrides['search_top_k']
            )
            future_path2 = executor.submit(
                self.retrieve_entities_by_triple_faiss,
                query_embedding,
                search_top_k=config_overrides['search_top_k']
            )
            path1_entity_results, path1_chunk_results = future_path1.result()
            path2_entity_results, path2_chunk_results  = future_path2.result()

        logger.info(f"  Path1 (Entity FAISS): {len(path1_entity_results)} entities, {len(path1_chunk_results)} chunks")
        logger.info(f"  Path2 (Triple FAISS): {len(path2_entity_results)} entities, {len(path2_chunk_results)} chunks")

        for result in path1_entity_results:
            result['source_phase'] = phase
        for result in path1_chunk_results:
            result['source_phase'] = phase
        for result in path2_entity_results:
            result['source_phase'] = phase
        for result in path2_chunk_results:
            result['source_phase'] = phase

        entity_hits = {}
        for hit in path1_entity_results + path2_entity_results:
            key = (hit["entity_id"], hit.get("triple"))
            previous = entity_hits.get(key)
            if previous is None or hit.get("triple_similarity", 0.0) > previous.get("triple_similarity", 0.0):
                entity_hits[key] = hit

        chunk_hits = {}
        for hit in path1_chunk_results + path2_chunk_results:
            chunk_hits.setdefault(hit["chunk_id"], hit)

        return list(entity_hits.values()), list(chunk_hits.values())


    def _compute_nodes_hash(self) -> str:
        import hashlib
        nodes_str = '|'.join(sorted(self.subgraph_nodes))
        return hashlib.md5(nodes_str.encode()).hexdigest()[:16]

    def _get_cache_paths(self) -> Dict[str, str]:
        if not self.cache_dir:
            return {}

        safe_name = self.subgraph_name.replace('/', '_').replace('\\', '_')
        return {
            'entity_index': os.path.join(self.cache_dir, f"{safe_name}_entity.faiss"),
            'entity_map': os.path.join(self.cache_dir, f"{safe_name}_entity_map.pkl"),
            'triple_index': os.path.join(self.cache_dir, f"{safe_name}_triple.faiss"),
            'triple_map': os.path.join(self.cache_dir, f"{safe_name}_triple_map.pkl"),
            'metadata': os.path.join(self.cache_dir, f"{safe_name}_metadata.pkl"),
            'triple_embeddings': os.path.join(self.cache_dir, f"{safe_name}_triple_embeddings.npy"),
            'triple2idx_map': os.path.join(self.cache_dir, f"{safe_name}_triple2idx_map.pkl"),
            'entity2idx_map': os.path.join(self.cache_dir, f"{safe_name}_entity2idx_map.pkl"),
        }

    def _load_faiss_indices_from_cache(self) -> bool:
        if not self.cache_dir:
            return False

        cache_paths = self._get_cache_paths()

        if not os.path.exists(cache_paths['entity_index']) or \
           not os.path.exists(cache_paths['entity_map']) or \
           not os.path.exists(cache_paths['metadata']):
            logger.debug(f"Cache not found for '{self.subgraph_name}'")
            return False

        try:
            import pickle
            with open(cache_paths['metadata'], 'rb') as f:
                cached_metadata = pickle.load(f)

            if cached_metadata.get('subgraph_nodes_hash') != self.cache_metadata['subgraph_nodes_hash']:
                logger.warning(f"Cache invalid for '{self.subgraph_name}': nodes changed")
                return False

            logger.info(f"📦 Loading entity FAISS index from cache for '{self.subgraph_name}'...")
            self.entity_index = faiss.read_index(cache_paths['entity_index'])
            with open(cache_paths['entity_map'], 'rb') as f:
                self.entity_map = pickle.load(f)

            logger.info(f"✅ Loaded entity index: {len(self.entity_map)} entities")

            logger.info(f"📦 Loading triple FAISS index from cache for '{self.subgraph_name}'...")
            self.triple_index = faiss.read_index(cache_paths['triple_index'])

            with open(cache_paths['triple_map'], 'rb') as f:
                self.triple_map = pickle.load(f)

            logger.info(f"✅ Loaded triple index: {len(self.triple_map)} triples")

            triple_emb_path = cache_paths['triple_embeddings']
            if os.path.exists(triple_emb_path):
                self.triple_embeddings = np.load(triple_emb_path)
            else:
                logger.warning(f"Triple embeddings file not found: {triple_emb_path}")
                self.triple_embeddings = None

            triple2idx_map_path = cache_paths['triple2idx_map']
            if os.path.exists(triple2idx_map_path):
                with open(triple2idx_map_path, 'rb') as f:
                    self.triple2idx_map = pickle.load(f)
            else:
                logger.warning(f"triple2idx_map file not found: {triple2idx_map_path}")
                self.triple2idx_map = {}

            entity2idx_map_path = cache_paths['entity2idx_map']
            if os.path.exists(entity2idx_map_path):
                with open(entity2idx_map_path, 'rb') as f:
                    self.entity2idx_map = pickle.load(f)
            else:
                logger.warning(f"entity2idx_map file not found: {entity2idx_map_path}")
                self.entity2idx_map = {}

            logger.info(f"✅ Cache loaded successfully for '{self.subgraph_name}'")
            return True

        except Exception as e:
            logger.warning(f"Failed to load cache for '{self.subgraph_name}': {e}")
            return False

    def _save_faiss_indices_to_cache(self):
        if not self.cache_dir:
            return

        cache_paths = self._get_cache_paths()

        try:
            import pickle

            logger.debug(f"💾 Saving entity FAISS index to cache for '{self.subgraph_name}'...")
            faiss.write_index(self.entity_index, cache_paths['entity_index'])

            with open(cache_paths['entity_map'], 'wb') as f:
                pickle.dump(self.entity_map, f)

            if self.entity2idx_map is not None:
                with open(cache_paths['entity2idx_map'], 'wb') as f:
                    pickle.dump(self.entity2idx_map, f)
            if self.triple_index is not None:
                logger.debug(f"💾 Saving triple FAISS index to cache for '{self.subgraph_name}'...")
                faiss.write_index(self.triple_index, cache_paths['triple_index'])

                with open(cache_paths['triple_map'], 'wb') as f:
                    pickle.dump(self.triple_map, f)
            if self.triple_embeddings is not None:
                np.save(cache_paths['triple_embeddings'], self.triple_embeddings)

            if self.triple2idx_map is not None:
                with open(cache_paths['triple2idx_map'], 'wb') as f:
                    pickle.dump(self.triple2idx_map, f)
            if self.chunk_index is not None:
                logger.debug(f"💾 Saving chunk FAISS index to cache for '{self.subgraph_name}'...")
                faiss.write_index(self.chunk_index, cache_paths['chunk_index'])

                with open(cache_paths['chunk_map'], 'wb') as f:
                    pickle.dump(self.chunk_map, f)
            with open(cache_paths['metadata'], 'wb') as f:
                pickle.dump(self.cache_metadata, f)

            logger.debug(f"✅ Cache saved for '{self.subgraph_name}'")

        except Exception as e:
            logger.warning(f"Failed to save cache for '{self.subgraph_name}': {e}")

    def release_memory(self):
        logger.debug(f"🗑️  Releasing memory for '{self.subgraph_name}'")

        if self.entity_index is not None:
            del self.entity_index
            self.entity_index = None

        if self.triple_index is not None:
            del self.triple_index
            self.triple_index = None

        if self.chunk_index is not None:
            del self.chunk_index
            self.chunk_index = None

        self.entity_map.clear()
        self.triple_map.clear()
        if hasattr(self, 'triple_embeddings'):
            del self.triple_embeddings
            self.triple_embeddings = None
        if hasattr(self, 'entity2idx_map'):
            self.entity2idx_map.clear()
        if hasattr(self, 'triple2idx_map'):
            self.triple2idx_map.clear()
        if hasattr(self, 'subgraph_nodes'):
            self.subgraph_nodes.clear()

        import gc
        gc.collect()

        logger.debug(f"✅ Memory released for '{self.subgraph_name}'")

    def is_memory_loaded(self) -> bool:
        return self.entity_index is not None

    def reload_indices(self):
        if self.is_memory_loaded():
            logger.debug(f"Indices for '{self.subgraph_name}' already loaded, skipping reload")
            return

        logger.info(f"🔄 Reloading FAISS indices for '{self.subgraph_name}'...")

        if not self._load_faiss_indices_from_cache():
            logger.info(f"  Cache not available, rebuilding indices...")
            self._build_entity_faiss_index()
            self._build_triple_faiss_index()
            if self.cache_dir:
                self._save_faiss_indices_to_cache()

        logger.info(f"✅ Indices reloaded for '{self.subgraph_name}'")

