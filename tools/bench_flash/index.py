"""Load the published graph through MoG with three verified local vector tables."""
import gc
import json
import resource
from types import SimpleNamespace
from unittest.mock import patch

from .inputs import (BASE, CHUNKS, DS, ENCODER, GRAPH, INDEX, REPO, REV, SCHEMA,
                     SIZES, STUDY, log, read, sha, validate)
from tools.flash_run.graph_loader import (ConditionalGraphIndex, ConfigManager,
                                           mog, np, torch)
from tools.flash_eval.metrics import scope_summary

KEY = 'MoGConditionalRetrieval'


def load_vectors():
    metadata = read(INDEX / 'index.json')
    sources = read(INDEX / 'sources.json')
    assert sha(INDEX / 'sources.json') == metadata['source_manifest']
    assert sources['base'] == BASE and sources['revision'] == REV and sources['dataset'] == DS
    assert sources['files'] == validate()
    assert sha(REPO/'tools/bench_flash/encode.py') == metadata['script_sha256']
    matrices = {}
    for kind, n in SIZES.items():
        log('Validating', kind, n)
        arr = INDEX / (kind+'.npy')
        assert sources['rows'][kind]['sha256'] == sha(INDEX / (kind+'.rows.jsonl'))
        info = metadata['matrices'][kind]
        assert info == read(INDEX / (kind+'.json')) and info['sha256'] == sha(arr)
        assert info['probes'] == 64 and info['min_direct_encode_cosine'] > .99999
        mat = np.load(arr, mmap_mode='r', allow_pickle=False)
        assert mat.shape == (n,384) and mat.dtype == np.float32
        for i in range(0,n,8192):
            assert np.max(abs(np.linalg.norm(mat[i:i+8192],axis=1)-1)) < 1e-5
        matrices[kind] = mat
    return metadata, matrices


def row_texts(kind):
    with (INDEX / (kind+'.rows.jsonl')).open(encoding='utf-8') as stream:
        for line in stream:
            yield json.loads(line)


def load_graph():
    metadata, vectors = load_vectors()
    entities = [key for key,_ in row_texts('entity')]
    assert len(entities) == SIZES['entity'] and entities == sorted(set(entities))
    erows = dict(zip(entities,vectors['entity'],strict=True))
    chunks = dict(row_texts('chunk'))
    assert len(chunks) == SIZES['chunk']
    def load_triples(index,cache_dir):
        assert tuple(entities) == index.entity_ids and len(index.triple_keys) == SIZES['triple']
        for row,(t,(key,text)) in enumerate(zip(index.triple_keys,row_texts('triple'),strict=True)):
            assert t == tuple(key) and ' '.join(index.display_triple(row)) == text, row
        return vectors['triple']

    def load_chunks(manager):
        assert chunks == manager.chunk_id2text
        manager.chunk_embeddings = dict(zip(chunks,torch.from_numpy(vectors['chunk'].copy()),strict=True))
        manager.chunk_texts = manager.chunk_id2text
        return True

    original = mog.GraphDataLoader.load
    def release_raw_json(loader):
        graph, meta = original(loader)
        loader.raw_data = None
        gc.collect()
        return graph, meta

    config = ConfigManager(config_path=str(REPO/'config/mog_config.yaml'),construction_mode='MoGBuild_maxE50',
                           retrieval_mode=KEY,overrides={'output':{'base_dir':str(STUDY/'work')},
                           'embeddings':{'model_name':str(ENCODER)},'retrieval':{'flash_final_reasoning':True}})
    ctl = config.retrieval
    assert ctl.top_k == ctl.final_context_top_k == 20 and ctl.final_original_question_slots == 4
    assert ctl.final_step_rerank and ctl.final_refine_tail and ctl.conditional.hub_exact_names
    assert ctl.flash_final_reasoning and ctl.conditional.entity_budget_pct == ctl.conditional.triple_budget_pct == 45
    log('Loading KG, checking triple and chunk alignment and building Hub shards')
    with patch.object(mog.GraphDataLoader,'load',release_raw_json), \
         patch.object(mog,'EntityEmbeddingManager',return_value=SimpleNamespace(entity_embeddings=erows)), \
         patch.object(mog.ChunkEmbeddingManager,'_load_cached_embeddings',load_chunks), \
         patch.object(ConditionalGraphIndex,'_load_or_encode_triples',load_triples):
        graph = mog.MixtureOfGraphRetriever(DS,str(GRAPH),config.output.cache_dir,str(CHUNKS.parent),
                                            20,str(SCHEMA),config,KEY)
    assert graph.index_inputs['encoder'] == metadata['encoder']
    assert graph.index_inputs['graph_sha256'] == sha(GRAPH) and graph.index_inputs['chunks_sha256'] == sha(CHUNKS)
    idx = graph.conditional_retriever
    assert len(idx.hubs) == 3 and len(idx.experts) == 24
    assert idx.index.triple_vectors is vectors['triple']
    assert graph.chunk_embedding_manager.faiss_index.ntotal == len(chunks)
    meta = dict(dataset=DS,inputs=graph.index_inputs,schema_sha256=sha(SCHEMA),
                index_sha256=sha(INDEX/'index.json'),sizes=SIZES,config_sha256=sha(REPO/'config/mog_config.yaml'),
                hubs={h.core.name:dict(entities=len(h.core.entities),shards=len(h.shards)) for h in idx.hubs},
                experts=len(idx.experts),mode=KEY,top_k=20,final_context_top_k=20,
                entity_budget_pct=45,triple_budget_pct=45,flash_final_reasoning=True,ircot=False)
    log('Ready',meta['hubs'],'RSS KiB',resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    return graph, meta


def smoke(graph):
    query = 'What is a data structure?'
    result = graph.retrieve(query,top_k=20)
    summary = scope_summary([result.search_scope])
    assert not summary['over_cap_steps'] and result.final_triples and result.final_chunk_ids
    assert set(result.final_chunk_ids) <= graph.chunk_id2text.keys()
    log('Offline retrieval smoke test passed',len(result.final_chunk_ids),len(result.final_triples))
    return dict(query=query,chunk_ids=result.final_chunk_ids,triples=result.final_triples,scope=result.search_scope)
