"""Use the v3 runtime and published vector tables without rebuilding the KB or its embeddings."""
import os
import sys
import logging
from types import SimpleNamespace
from unittest.mock import patch
from pathlib import Path
from .freeze import REPO, HERE, ARCHIVE

os.environ.update(PYTHON_DOTENV_DISABLED='1',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',
                  OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',
                  TOKENIZERS_PARALLELISM='false',CUDA_VISIBLE_DEVICES='')
sys.path.insert(0,str(REPO))
logging.disable(logging.CRITICAL)
import torch
from config import ConfigManager
from models.retriever import mixture_of_graph_retriever as mog
from models.retriever.modules.conditional_index import ConditionalGraphIndex
from models.retriever.modules.graph_agentic_decomposer import GraphAgenticDecomposer
from models.retriever.mixture_of_graph_question_answer_pipeline import MixtureOfGraphQuestionAnswerPipeline
from models.utils import LLMCompletionCall
from common import CACHE, check_p, vectors, np, digest
from threadpoolctl import threadpool_limits
torch.set_num_threads(1)
torch.set_num_interop_threads(1)
ENCODER=ARCHIVE/'inference_probe/work/all-MiniLM-L6-v2'
for cls in (mog.MixtureOfGraphRetriever, GraphAgenticDecomposer, MixtureOfGraphQuestionAnswerPipeline,LLMCompletionCall):
    assert Path(sys.modules[cls.__module__].__file__).is_relative_to(REPO)


def load_graph(ds):
    print(ds,'checking published files',flush=True)
    graph,chunkfile,schema=[check_p(ds,i) for i in range(3)]
    entities,ev=vectors(ds,'entity')
    triplekeys,tv=vectors(ds,'triple')
    ids,cv=vectors(ds,'chunk')
    supplemental=CACHE/f'{ds}_added.npz'
    with np.load(supplemental,allow_pickle=False) as extra:
        ids+=extra['names'].tolist()
        cv=np.vstack((cv,extra['emb']))
    assert len(set(ids))==len(ids)==len(cv)
    erows=dict(zip(entities,ev,strict=True))
    lookup={(u,r,v):i for i,(u,v,r) in enumerate(triplekeys)}
    assert len(lookup)==len(tv)
    def load_triples(index,cache_dir):
        assert set(index.entity_ids)==erows.keys() and set(index.triple_keys)==lookup.keys()
        return tv[np.fromiter((lookup[t] for t in index.triple_keys),dtype=np.int32)]
    def load_chunks(manager):
        assert set(manager.chunk_id2text)==set(ids)
        manager.chunk_embeddings=dict(zip(ids,torch.from_numpy(cv),strict=True))
        manager.chunk_texts=manager.chunk_id2text
        return True
    config=ConfigManager(config_path=str(REPO/'config/mog_config.yaml'),construction_mode='MoGBuild_maxE50',
         retrieval_mode='MoGConditionalRetrieval',overrides={'output':{'base_dir':str(HERE/'work')},
         'embeddings':{'model_name':str(ENCODER)}})
    ctl=config.retrieval
    assert ctl.top_k==ctl.final_context_top_k==20 and ctl.final_original_question_slots==4
    assert ctl.final_step_rerank and ctl.final_refine_tail and ctl.conditional.hub_exact_names
    assert ctl.conditional.entity_budget_pct==ctl.conditional.triple_budget_pct==45
    print(ds,'loading v3 retriever',len(entities),len(lookup),len(ids),flush=True)
    with patch.object(mog,"EntityEmbeddingManager",return_value=SimpleNamespace(entity_embeddings=erows)),\
         patch.object(mog.ChunkEmbeddingManager,"_load_cached_embeddings",load_chunks),\
         patch.object(ConditionalGraphIndex,"_load_or_encode_triples",load_triples):
        wrapper=mog.MixtureOfGraphRetriever(ds,str(graph),config.output.cache_dir,str(chunkfile.parent),
                                           20,str(schema),config,"MoGConditionalRetrieval")
    metadata={"dataset":ds,"inputs":wrapper.index_inputs,"schema_sha256":digest(schema),
              "supplemental_sha256":digest(supplemental),"entities":len(entities),"triples":len(lookup),
              "chunks":len(ids),"config_sha256":digest(REPO/"config/mog_config.yaml")}
    print(ds,"ready",flush=True)
    return wrapper,schema,metadata


if __name__=='__main__':
    with threadpool_limits(limits=1):
        wrapper, schema, meta=load_graph("hotpot")
        result=wrapper.retrieve("What year was the film released?",top_k=20)
        print(len(result.final_chunk_ids),result.search_scope['entity_scan_fraction'],result.search_scope['triple_scan_fraction'])
        embedding=wrapper.chunk_embedding_manager.encode_query('test')
        print('encoded dimension',embedding.shape)
