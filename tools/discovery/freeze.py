"""Pin all four QA files, prior KG/index fingerprints and support aliases."""
from collections import Counter
import os
from pathlib import Path

from tools.bench_flash.inputs import (ARCHIVE, BASE, DS, INDEX, REPO, REV, SCHEMA, STUDY,
                                     checked, code, files, log, plan, read, save, sha)
from tools.bench_flash.sample import get_sample

DATASETS = ('hotpot','2wiki','musique',DS)
MODEL = 'deepseek-v4.1-flash-1214-official'
URL = 'https://discovery-api.intern-ai.org.cn/v1'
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


def freeze():
    os.umask(0o077)
    git=code()
    (STUDY/'input').mkdir(exist_ok=True)
    summary={}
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
        summary[ds]=dict(n=len(rows),kinds=Counter(x['kind'] for x in rows),
                         unique_stems=len({x['stem'] for x in rows}),match_n=sum(x['kind']!='OE' for x in rows),
                         qa_sha256=sha(released_paths[3]),input_sha256=sha(filename(ds)),
                         support_sha256=sha(gold) if gold else None,graph=prior)
        log(ds,len(rows),'IDs verified','Match denominator',summary[ds]['match_n'])
    assert sum(v['n'] for v in summary.values())==4018
    save(STUDY/'manifest.json',dict(freeze_git=git,base=BASE,revision=REV,model=MODEL,url=URL,
        mode='plain',thinking='initial_answer only',top_chunks=20,top_triples=20,sub_query_cap=.45,
        temperature=.3,match='exclude GraphRAG-Bench OE only',datasets=summary))


if __name__=='__main__':
    freeze()
