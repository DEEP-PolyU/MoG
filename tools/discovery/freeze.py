"""Pin all four QA files, prior KG/index fingerprints and support aliases."""
from collections import Counter
import os
import random
import subprocess

from .settings import MODEL, URL, SEED, TEMPERATURE
from pathlib import Path

from tools.bench_flash.inputs import (ARCHIVE, BASE, DS, INDEX, REPO, REV, SCHEMA, STUDY,
                                     checked, files, log, plan, read, save, sha)
from tools.bench_flash.sample import get_sample

DATASETS = ('hotpot','2wiki','musique',DS)
ROOT = REPO.parent/'validation'
PRIOR = {d:ROOT/('e2e_graphrag_bench_strict_20x20_2991' if d==DS else 'e2e_strict_20x20_flash_2991') for d in DATASETS}


def filename(ds):
    return STUDY/'input'/(ds+'.json')


def released(ds):
    if ds==DS:
        rows = get_sample(full=True)['items']
        assert len(rows)==1018 and sum(x['kind']!='OE' for x in rows)==749
    else:
        rel,path = list(plan(ds).items())[3]
        assert checked(path,files[rel])
        rows = [dict(question_id=f'{ds}_{i}',index=i,kind='QA',stem=x['question'],
                     question=x['question'],ground_truth=x['answer']) for i,x in enumerate(read(path))]
        assert len(rows)==1000
    assert len({r['question_id'] for r in rows})==len(rows)
    assert all(r['question'].strip() and isinstance(r['ground_truth'],str) for r in rows)
    return rows


def prior_meta(ds):
    return read(PRIOR[ds]/('graph_inputs.json' if ds==DS else f'{ds}_inputs.json'))


def revision():
    cmd = ["git", "-C", str(REPO)]
    assert __debug__ and not subprocess.check_output(cmd+["status", "--porcelain"]), "Dirty checkout"
    return subprocess.check_output(cmd+["rev-parse", "HEAD"], text=True).strip()


def pilot(ds, rows, rng):
    if ds == DS:
        ids = [i for k in ("FB", "MC", "MS", "OE", "TF")
               for i in rng.sample([x["index"] for x in rows if x["kind"] == k], 2)]
    else:
        ids = rng.sample(range(len(rows)), 10)
    assert len(set(ids)) == 10 and all(rows[i]["index"] == i for i in ids)
    return [rows[i]["question_id"] for i in ids]


def freeze():
    os.umask(0o077)
    if not __debug__:
        raise RuntimeError("Do not disable validation")
    git=revision()
    (STUDY/'input').mkdir(exist_ok=True)
    summary={}
    rng=random.Random(SEED)
    for ds in DATASETS:
        rows=released(ds)
        prior=prior_meta(ds)
        released_paths=list(plan(ds).values())
        assert sha(released_paths[0])==prior['inputs']['graph_sha256']
        assert sha(released_paths[1])==prior['inputs']['chunks_sha256']
        assert sha(released_paths[2])==prior['schema_sha256']
        if ds==DS:
            assert sha(INDEX/'index.json')==prior['index_sha256']
            gold=None
        else:
            trace=ARCHIVE/'offline_round1/traces'/f'{ds}_support.json'
            assert sha(trace)==read(PRIOR[ds]/'report/support_ids.json')[ds]['sha256']
            group={x['qid']:x['gold'] for x in read(trace)}
            assert set(group)=={x['question_id'] for x in rows}
            gold=STUDY/'input'/(ds+'_support.json')
            save(gold,group)
        save(filename(ds),rows)
        summary[ds]=dict(n=len(rows),pilot=pilot(ds,rows,rng),kinds=Counter(x['kind'] for x in rows),
                         unique_stems=len({x['stem'] for x in rows}),match_n=sum(x['kind']!='OE' for x in rows),
                         qa_sha256=sha(released_paths[3]),input_sha256=sha(filename(ds)),
                         support_sha256=sha(gold) if gold else None,graph=prior)
        log(ds,len(rows),'IDs verified','Match denominator',summary[ds]['match_n'])
    assert sum(v['n'] for v in summary.values())==4018
    save(STUDY/'manifest.json',dict(freeze_git=git,base=BASE,revision=REV,model=MODEL,url=URL,
        mode='plain',thinking='initial_answer only',top_chunks=20,top_triples=20,sub_query_cap=.45,
        temperature=TEMPERATURE,stream=False,sampling_seed=SEED,request_seed=SEED,replicates=1,
        sampling="Random(0) shared in DATASETS order, 10 without replacement, 2/type for GraphRAG-Bench",match='exclude GraphRAG-Bench OE only',datasets=summary))


if __name__=='__main__':
    freeze()
