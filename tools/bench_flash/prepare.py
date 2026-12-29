"""Use the production entity, chunk and head-based triple texts in index row order."""
from .inputs import *
import gc
import logging
import resource


def prepare():
    os.umask(0o077)
    logging.disable(logging.CRITICAL)
    version=code()
    log('Checking released KG and local model')
    hashes=validate()
    from models.retriever.faiss_embedding.entity_embedding_manager import EntityEmbeddingManager
    from models.retriever.modules.conditional_index import _display_name
    from models.retriever.retrieval_utils.graph_data_loader import GraphDataLoader
    from models.utils.chunk_store import read_graph_chunks
    from config import ConfigManager
    cfg=ConfigManager(config_path=str(REPO/'config/mog_config.yaml'), construction_mode='MoGBuild_maxE50',
                      retrieval_mode='MoGConditionalRetrieval',overrides={'output':{'base_dir':str(STUDY/'work')}})
    loader=GraphDataLoader(DS,str(GRAPH),cfg)
    log('Reading KG')
    g,meta=loader.load()
    loader.raw_data=None
    gc.collect()
    stats=meta['metadata']
    assert g.number_of_nodes()==stats['total_nodes']==483617
    assert g.number_of_edges()==stats['total_edges']==1318362
    sub=meta['mixture_of_graph']['subGraphs']
    assert sum(k.startswith('Shared') for k in sub)==3
    assert sum(k.startswith('Expert') for k in sub)==24
    path,docs,checksum=read_graph_chunks(CHUNKS.parent,DS,stats)
    assert path==CHUNKS and len(docs)==len(read(CORPUS))==SIZES['chunk']
    log('Collecting texts',g.number_of_nodes(),g.number_of_edges())
    manager=EntityEmbeddingManager.__new__(EntityEmbeddingManager)
    manager.graph,manager.chunk_id2text=g,docs
    ent=sorted(k for k,a in g.nodes(data=True) if a['label']=='entity')
    assert len(ent)==SIZES['entity']
    assert {c for info in sub.values() for c in info['member_nodes']}==set(ent)
    assert all(manager._extract_chunk_id(g.nodes[k]) in docs for k in ent)
    names={k:_display_name(a['properties'].get('name',k)) for k,a in g.nodes(data=True)}
    def entity_text(k):
        text=manager._extract_entity_full_content(k,g.nodes[k])
        return text if text and len(text.strip())>5 else names[k]
    triples=sorted({(u,str(a.get('relation','related_to')),v)
                    for u,v,a in g.out_edges(ent,data=True)})
    sources={'entity':((k,entity_text(k)) for k in ent),
             'triple':((t,' '.join((names[t[0]],t[1],names[t[2]]))) for t in triples),
             'chunk':((k,docs[k]) for k in sorted(docs))}
    manifest=dict(source_git=version,base=BASE,revision=REV,files=hashes,dataset=DS,metadata=stats,rows={})
    for kind,records in sources.items():
        out=INDEX/f'{kind}.rows.jsonl'
        tmp=out.with_suffix('.tmp')
        with tmp.open('w') as f:
            for n,(key,text) in enumerate(records,1):
                assert isinstance(text,str)
                f.write(json.dumps([key,text],ensure_ascii=False,separators=(',',':'))+'\n')
        assert n==SIZES[kind]
        if out.exists():
            assert sha(tmp)==sha(out)
        tmp.replace(out)
        manifest['rows'][kind]=dict(count=n,sha256=sha(out))
        log(kind,n)
    save(INDEX/'sources.json',manifest)
    log('Inputs ready. Max RSS KiB',resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


if __name__=='__main__':
    prepare()
