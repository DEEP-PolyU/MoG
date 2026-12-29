
import mog_telemetry as telemetry
from typing import Any, Collection, Dict, List
import torch
from ...utils import logger

class ResultsFusionEngine:
    def __init__(self, config, chunk_embedding_manager, entity_embedding_manager):
        self.config = config
        self.chunk_embedding_manager = chunk_embedding_manager
        self.entity_embedding_manager = entity_embedding_manager
        logger.info("🔀 Initialized ResultsFusionEngine")

    def fuse_results(
            self,
            entity_results: Dict[str, List[Dict]],
            chunk_results: Dict[str, List[Dict]],
            query_embedding,
            chunk_id2text: Dict[str, str],
            final_top_k: int = 5,
            *,
            priority_chunk_ids: Collection[str] = (),
    ) -> (List[str], List[Any]):

        logger.info("🔀 Starting chunk-level results fusion with query-based re-ranking...")
        all_entities = set()
        chunk_dict = {}
        triple_dict = {}
        triple_path_list = []

        def add_chunk_retrieval_result_to_chunk_dict(result, source):
            chunk_id = result.get('chunk_id')
            if chunk_id not in chunk_id2text:
                raise KeyError(f"chunk_id {chunk_id} not found in chunk_id2text mapping!")

            if chunk_id not in chunk_dict:
                chunk_dict[chunk_id] = {
                    'chunk_text': chunk_id2text[chunk_id],
                    'sources': source
                }

        def add_entity_retrieval_result_to_chunk_dict(result, source):
            entity_id = result.get('entity_id')
            if 'entity' in entity_id:
                all_entities.add(entity_id)
            chunk_id = result.get('chunk_id')
            if chunk_id:
                add_chunk_retrieval_result_to_chunk_dict(result, source)

            triple = result.get('triple', None)
            if triple:
                triple_similarity = result.get('triple_similarity', 0.0)
                previous = triple_dict.get(triple)
                if previous is None or triple_similarity > previous['triple_similarity']:
                    triple_dict[triple] = {
                        'target_entity': result.get('entity_id'),
                        'triple_similarity': triple_similarity,
                        'chunk_id': chunk_id,
                        'sources': source
                    }

            triple_path = result.get('triple_path', None)
            if triple_path:
                path_str = " -> ".join(['({}, {}, {})'.format(*triple) for triple in triple_path])
                if path_str not in triple_path_list:
                    triple_path_list.append(path_str)

        for subGraph_id, results in entity_results.items():
            for result in results:
                add_entity_retrieval_result_to_chunk_dict(result, subGraph_id)

        for subGraph_id, results in chunk_results.items():
            for result in results:
                add_chunk_retrieval_result_to_chunk_dict(result, subGraph_id)

        logger.info(f"  Collected {len(chunk_dict)} unique chunks (strict deduplication)")

        chunk_ids = list(chunk_dict.keys())
        valid_chunk_ids = []
        for chunk_id in chunk_ids:
            chunk_embed = self.chunk_embedding_manager.get_chunk_embedding(chunk_id)
            if chunk_embed is None:
                logger.error(f"Embedding not found for chunk_id={chunk_id}!")
            else:
                valid_chunk_ids.append(chunk_id)

        logger.info(f"  {len(valid_chunk_ids)} chunks with available embedding.")

        chunk_scores = []
        if valid_chunk_ids:
            similarity_map = self.chunk_embedding_manager.batch_chunk_similarity(
                query_embedding=query_embedding,
                chunk_id_list=valid_chunk_ids
            )
            for chunk_id in valid_chunk_ids:
                if chunk_id in similarity_map:
                    score = similarity_map[chunk_id]
                    chunk_info = chunk_dict[chunk_id]
                    chunk_scores.append((chunk_id, score, chunk_info))
                else:
                    logger.warning(f"Missing similarity score for chunk_id={chunk_id}.")
        else:
            logger.warning("No chunk embeddings available, returning empty result.")

        sorted_chunks = []
        seen_texts = set()
        priority_texts = {chunk_dict[chunk_id]["chunk_text"] for chunk_id in priority_chunk_ids
                          if chunk_id in chunk_dict}
        ranked_chunks = sorted(chunk_scores, key=lambda hit: (
            hit[2]["chunk_text"] not in priority_texts, -hit[1], hit[0],
        ))
        for chunk_id, score, info in ranked_chunks:
            if len(sorted_chunks) >= final_top_k:
                break
            text = info["chunk_text"]
            if text not in seen_texts:
                sorted_chunks.append((chunk_id, score, info))
                seen_texts.add(text)

        final_chunk_ids = [chunk_id for chunk_id, _, _ in sorted_chunks]

        logger.info(f"✅ Fusion completed: {len(final_chunk_ids)} chunks (Top-{final_top_k})")
        final_entity_ids = list(all_entities)
        for i, (chunk_id, score, chunk_info) in enumerate(sorted_chunks):
            logger.info(
                f"  {i + 1}. chunk={chunk_id}, chunk similarity={score:.4f}, sources={chunk_info['sources']}."
            )

        sorted_triple_list = sorted(
            triple_dict.keys(),
            key=lambda triple: (-triple_dict[triple]['triple_similarity'], triple),
        )[:final_top_k]

        for i, triple in enumerate(sorted_triple_list):
            logger.info(
                f"  {i + 1}. triple={triple}, triple_similarity={triple_dict[triple]['triple_similarity']:.4f}, sources={triple_dict[triple]['sources']}, "
            )
        part = telemetry.step()
        if part is not None:
            part["chunk_ranking"] = [dict(id=cid, score=float(score), priority=info["chunk_text"] in priority_texts)
                                     for cid, score, info in ranked_chunks]
            part["top_triples"] = [dict(triple=t, score=float(triple_dict[t]["triple_similarity"]))
                                   for t in sorted_triple_list]
        return final_chunk_ids, sorted_triple_list, triple_path_list, final_entity_ids

    def get_fusion_stats(
        self,
        entity_results: Dict[str, List[Dict]],
        final_chunk_ids: List[str],
        final_triples: List[Any],
        final_triple_paths:List[Any]
    ) -> Dict[str, Any]:
        stats = {
            'retrieved_entities': sum(len({hit['entity_id'] for hit in hits}) for hits in entity_results.values()),
            'final_chunk_count': len(final_chunk_ids),
            'final_triple_count': len(final_triples),
            'final_triple_path_count': len(final_triple_paths)
        }

        return stats
