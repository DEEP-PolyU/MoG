"""Build aligned normalized float32 matrices. Cache identical MiniLM inputs, never merge IDs."""
from .inputs import *
from collections import defaultdict
import fcntl
import gc
import itertools
import multiprocessing
import resource
import time

import numpy as np
import torch
from sentence_transformers import SentenceTransformer
from models.utils.embedding_identity import embedding_identity

WORKERS = 7
DIM = 384
BLOCK = 16384
model = None


def encode_equal_length(tokens):
    # No padding is required because a batch contains a single token length.
    ids = torch.from_numpy(np.frombuffer(b''.join(tokens),dtype='<u2').reshape(len(tokens),-1).astype('int64'))
    with torch.inference_mode():
        inputs = dict(input_ids=ids, token_type_ids=torch.zeros_like(ids), attention_mask=torch.ones_like(ids))
        y = model(inputs)['sentence_embedding']
        return torch.nn.functional.normalize(y,p=2,dim=1).numpy()


def batches(seq):
    i = 0
    while i<len(seq):
        width=len(seq[i])
        upper=min(len(seq),i+min(160,max(4,3072//(width//2))))
        j=i+1
        while j<upper and len(seq[j])==width:
            j+=1
        yield seq[i:j]
        i=j


def load_rows(kind):
    mapping={}
    rows=[]
    lengths=0
    selected={}
    probe=set(np.linspace(0,SIZES[kind]-1,num=64,dtype=int).tolist())
    with (INDEX/f'{kind}.rows.jsonl').open() as stream:
        while group:=list(itertools.islice(stream,2048)):
            texts=[json.loads(line)[1] for line in group]
            batch=model.tokenizer([text.strip() for text in texts],padding=False,truncation='longest_first',
                max_length=model.max_seq_length,return_attention_mask=False,return_token_type_ids=False)
            for text,ids in zip(texts,batch['input_ids'],strict=True):
                if len(rows) in probe:
                    selected[len(rows)]=text
                token_ids=np.asarray(ids,dtype='<u2').tobytes()
                rows.append(mapping.setdefault(token_ids,len(mapping)))
                lengths+=len(ids)
    assert len(rows)==SIZES[kind]
    order=sorted(mapping,key=len)
    rev=np.empty(len(order),dtype=np.int32)
    for i,key in enumerate(order):
        rev[mapping[key]]=i
    return order,rev[np.asarray(rows)],selected,lengths


def build(kind,pool,settings):
    start=time.monotonic()
    save(INDEX/f'{kind}.build.json',settings)
    dest=INDEX/f'{kind}.npy'
    meta=INDEX/f'{kind}.json'
    if meta.exists():
        assert sha(dest)==read(meta)['sha256']
        return read(meta)
    log('Tokenizing',kind)
    order,lookup,probe,total=load_rows(kind)
    tokens=sum(len(t)//2 for t in order)
    log(kind,'rows',len(lookup),'unique model inputs',len(order),'tokens',tokens)
    work=INDEX/'checkpoints'/kind
    work.mkdir(parents=True,exist_ok=True)
    # Scatter to RAM. Write the completed matrix to block storage sequentially.
    result=np.empty((len(lookup),DIM),dtype=np.float32)
    keys=lookup.argsort(kind='stable')
    done=0
    for i in range(0,len(order),BLOCK):
        group=order[i:i+BLOCK]
        file=work/f'{i:07}.npy'
        if file.exists():
            block=np.load(file,allow_pickle=False)
        else:
            block=np.concatenate(list(pool.imap(encode_equal_length,batches(group),chunksize=1)))
            tmp=file.with_suffix('.tmp')
            with tmp.open('wb') as f:
                np.save(f,block,allow_pickle=False)
            tmp.replace(file)
        assert block.shape==(len(group),DIM) and block.dtype==np.float32
        assert np.max(np.abs(np.linalg.norm(block,axis=1)-1)) < 1e-5
        lo,hi=np.searchsorted(lookup,[i,i+len(group)],sorter=keys)
        pos=keys[lo:hi]
        result[pos]=block[lookup[pos]-i]
        done+=sum(len(t)//2 for t in group)
        log(kind,i+len(group),'/',len(order),'model inputs',done,'/',tokens,'tokens',round(done/(time.monotonic()-start)),'tokens/s')
    baseline=model.encode(list(probe.values()),batch_size=24,normalize_embeddings=True,show_progress_bar=False)
    checks=np.sum(result[list(probe)]*baseline,axis=1)
    assert checks.min()>.99999
    assert np.max(np.abs(np.linalg.norm(result,axis=1)-1)) < 1e-5
    with dest.with_suffix('.building').open('wb') as f:
        np.save(f,result,allow_pickle=False)
        f.flush()
        os.fsync(f.fileno())
    del result
    dest.with_suffix('.building').replace(dest)
    info=dict(kind=kind,shape=[len(lookup),DIM],dtype='float32',sha256=sha(dest),
              distinct_model_inputs=len(order),total_tokens=total,encoded_tokens=tokens,
              probes=len(checks),min_direct_encode_cosine=float(checks.min()))
    save(meta,info)
    log('Built',kind,info)
    return info


def main():
    global model
    os.umask(0o077)
    lock=(INDEX/'.encode.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    git=code()
    model=SentenceTransformer(str(ENCODER),device='cpu',local_files_only=True)
    model.eval()
    assert model.max_seq_length==256 and len(model.tokenizer)<65536 and not model[0].do_lower_case
    assert model.get_sentence_embedding_dimension()==DIM
    identity=embedding_identity(str(ENCODER),model)
    sources=read(INDEX/'sources.json')
    assert sources['base']==BASE
    settings=dict(index_version=1,format='L2 normalized matrix, sorted row ids, exact inner product',
                  encoder=identity,source_manifest=sha(INDEX/'sources.json'),script_sha256=sha(__file__),
                  torch=torch.__version__,workers=WORKERS)
    previous=INDEX/'interrupted-19117ae'/'triple.build.json'
    if previous.exists():
        # This version changes only matrix assembly after encoding each input.
        old=read(previous)
        assert old['script_sha256']=='d985bb6358fa9eb1a662470d1a0c5c44ed36e486690062e24f35a45f5da6bb33'
        assert old==dict(settings,script_sha256=old['script_sha256'])
        log('Compatible checkpoints from 19117ae',len(list((INDEX/'checkpoints'/'triple').glob('*.npy'))))
    log('Encoding locally',identity)
    matrices={}
    with multiprocessing.get_context('fork').Pool(WORKERS) as pool:
        for kind in ('triple','chunk','entity'):
            assert sha(INDEX/f'{kind}.rows.jsonl')==sources['rows'][kind]['sha256']
            matrices[kind]=build(kind,pool,settings)
            gc.collect()
    save(INDEX/'index.json',dict(**settings,matrices=matrices,build_git=git))
    log('Complete',sum(x['shape'][0] for x in matrices.values()),'vectors. Peak parent KiB',resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


if __name__=='__main__':
    main()
