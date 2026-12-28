"""Paired production run with prefix sharing, question-level isolation and exact-prompt retries."""
import os
import sys
if os.getenv("PYTHONHASHSEED")!="2990":
    os.environ["PYTHONHASHSEED"]="2990"
    os.execv(sys.executable, [sys.executable, "-B", "-m", "tools.flash_run.run_study", *sys.argv[1:]])
os.umask(0o077)
from pathlib import Path
from .freeze import ALGORITHM_GIT, HERE, DATASETS, MODES, check_repo, digest, require
import gc
import time
import threading
import collections
import traceback
import fcntl
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from .model_check import connect
from .graph_loader import (load_graph, GraphAgenticDecomposer, MixtureOfGraphQuestionAnswerPipeline,
                          threadpool_limits, torch)
from .meter import Meter, OPTIONS, read, save, now, add_usage, log_event, STOP

CAP_FIELDS=("entity_scan_fraction","triple_scan_fraction","entity_scope_fraction","triple_scope_fraction")
SAMPLE=read(HERE/'sample.json')
CONCURRENCY=8
LOCK=threading.RLock()


def note(msg):
    line=f"{now()} {msg}"
    print(line,flush=True)
    with (HERE/"progress.log").open("a") as f:
        print(line,file=f)


def checkpoint(qid,mode):
    return HERE/"cases"/qid/(mode+".json")


def trace(items):
    out=[]
    for index,step in enumerate(items,1):
        scope=step['search_scope']
        assert scope['budget_unit']=='sub_query' and all(0<=scope[k]<=.45 for k in CAP_FIELDS)
        assert len(step['retrieved_chunks'])<=20
        out.append(dict(step=index,query=scope['query'],chunks=step['retrieved_chunks'],
                        experts=step['activated_experts'],triples=len(step['retrieved_triples']),
                        paths=len(step['retrieved_triple_paths']),scope=scope))
    return out


def process(ds,i,question,reference,graph,schema,client):
    qid=f'{ds}_{i}'
    if all(checkpoint(qid,mode).is_file() for mode in MODES):
        return
    started=time.monotonic()
    cfg=graph.config
    key="MoGConditionalRetrieval"
    met=Meter(client,qid)
    # Inject the metered SDK adapter. Other methods and prompts come from the tagged worktree.
    dec=GraphAgenticDecomposer.__new__(GraphAgenticDecomposer)
    dec.config,dec.dataset_name,dec.llm_client=cfg,ds,met
    pipe=MixtureOfGraphQuestionAnswerPipeline.__new__(MixtureOfGraphQuestionAnswerPipeline)
    pipe.config,pipe.llm_client=cfg,met
    met.phase="decompose"
    sub=dec.question_decomposition(question,str(schema))
    if met.error:
        raise met.error
    assert len(met.calls)==1 and sub
    met.phase="sub_answer"
    answers,parts,*_=pipe.iterative_subquestions_processing(graph,sub,20,question,key)
    assert len(answers)==len(parts)==len(sub) and len(met.calls)==1+len(sub)
    base_trace=trace(parts)
    prefix=list(met.calls)
    bundle={k:[v for p in parts for v in p[k]] for k in (
        "activated_experts","retrieved_chunks","retrieved_chunk_contents","retrieved_triples","retrieved_triple_paths")}
    # Both methods include this same initial answer and subsequent IRCoT acts on it.
    first=None
    output={}
    for mode,suffix in (("plain",""),("ircot5","_irCoT-5")):
        met.calls=list(prefix)
        met.phase="final"
        answer,extra,n_steps,_,ids=pipe.final_query_processing(graph,answers,question,20,bundle,key+suffix,
                                      per_step_chunk_ids=[p["retrieved_chunks"] for p in parts])
        initial=met.calls[len(prefix)]
        assert initial["stage"]=="initial_answer"
        if first is None:
            first=initial['key']
        assert initial['key']==first
        stages=collections.Counter(r["stage"] for r in met.calls)
        assert (n_steps==0 if mode=="plain" else 1<=n_steps<=5)
        assert stages["ircot_reason"]==n_steps and stages["ircot_answer"]==int(mode=="ircot5")
        assert stages["initial_answer"]==1 and len(extra)<=n_steps
        additional=trace(extra)
        assert 0<len(ids)<=20 and len(ids)==len(set(ids))
        assert set(ids)<={cid for step in base_trace+additional for cid in step["chunks"]}
        clean=[" ".join(graph.chunk_id2text[cid].split()) for cid in ids]
        assert len(set(clean))==len(ids)
        assert answer.strip()
        output[mode]=dict(dataset=ds,question_id=qid,mode=mode,question=question,generated_answer=answer,
            sub_questions=sub,sub_answers=[a["answer"] for a in answers],sub_retrieval=base_trace,
            ircotstep=n_steps,ircot_retrieval=additional,final_chunk_ids=ids,requests=list(met.calls),
            online=add_usage(met.calls))
    # The reference is used exclusively here, after both predictions have been generated.
    for mode,record in output.items():
        met.phase="judge"
        met.calls=list(record["requests"])
        verdict=met.eval(question,reference,record['generated_answer'])
        assert verdict in ("0","1")
        record.update(ground_truth=reference,correct=int(verdict),requests=list(met.calls),
                      judge=add_usage(met.calls[-1:]),including_judge=add_usage(met.calls),completed_at=now())
        path=checkpoint(qid,mode)
        if not path.exists():
            save(path,record)
        else:
            assert read(path)['requests']==record['requests']
    note(f"{qid} sub={len(sub)} ircot={n_steps} tokens={output['plain']['online']['total_tokens']}/{output['ircot5']['online']['total_tokens']} seconds={time.monotonic()-started:.1f}")


def completed(ds):
    return sum(all(checkpoint(f"{ds}_{i}",m).exists() for m in MODES) for i in SAMPLE['datasets'][ds]['sample'])


def run_dataset(ds,client):
    entries=SAMPLE['datasets'][ds]
    indices=entries['sample']
    expected = SAMPLE["n"]
    assert len(set(indices)) == len(indices) == expected
    if completed(ds) == expected:
        return
    qa_path=Path(entries['qa'])
    assert digest(qa_path.read_bytes())==entries['qa_sha256']
    qa=read(qa_path)
    graph,schema,metadata=load_graph(ds)
    # Serialize calls to the one shared local encoder. SDK requests are concurrent.
    encode=graph.qa_encoder.encode
    def safe_encode(*args,**kwargs):
        with LOCK:
            return encode(*args,**kwargs)
    graph.qa_encoder.encode=safe_encode
    meta=HERE/f"{ds}_inputs.json"
    if meta.exists():
        assert read(meta)==metadata
    else:
        save(meta,metadata)
    def one(i):
        if STOP.is_set():
            return
        item=qa[i]
        return process(ds,i,item['question'],item['answer'],graph,schema,client)
    # First pair verifies the entire code path, stage counts, usage fields and scope.
    one(indices[0])
    note(f"{ds} first pair verified")
    failed=[]
    with ThreadPoolExecutor(max_workers=CONCURRENCY) as pool:
        jobs={pool.submit(one,i):i for i in indices[1:]}
        for future in as_completed(jobs):
            try:
                future.result()
            except Exception as exc:
                i=jobs[future]
                failed.append(i)
                tb=traceback.extract_tb(exc.__traceback__)
                log_event('errors.jsonl',dict(qid=f"{ds}_{i}",kind=type(exc).__name__,
                    locations=[f"{Path(t.filename).name}:{t.lineno}" for t in tb]))
                note(f"{ds}_{i} failed {type(exc).__name__} at {tb[-1].name}:{tb[-1].lineno}")
                if STOP.is_set() or len(failed)>=4:
                    STOP.set()
                    break
    if not STOP.is_set():
        for i in failed:
            one(i)
    note(f"{ds} pairs {completed(ds)}/{expected}")
    if STOP.is_set():
        raise RuntimeError("stopped after service or repeated errors")


def main():
    lock=(HERE/".process.lock").open("a")
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    runner_git = check_repo()
    require(SAMPLE["new_git"] == ALGORITHM_GIT and SAMPLE["runner_git"] == runner_git, "Wrong run revision")
    manifest=dict(git=ALGORITHM_GIT,runner_git=runner_git,options=OPTIONS,sample_sha256=digest((HERE/"sample.json").read_bytes()),
                  top_k=20,final_top_k=20,entity_pct=45,triple_pct=45,ircot_max=5,
                  concurrency=CONCURRENCY,cache="Within question, identical stage ordinal and request body",
                  shared="decomposition, subanswers, initial answer, identical judge requests",
                  judge="MoG LLMCompletionCall.eval",token_source="API response.usage")
    if (HERE/"run.json").exists():
        assert read(HERE/"run.json")==manifest
    else:
        save(HERE/"run.json",manifest)
    note('Starting v3 accuracy study')
    with connect() as client,threadpool_limits(limits=1):
        for ds in DATASETS:
            note(f"{ds} starting, complete={completed(ds)}")
            run_dataset(ds,client)
            gc.collect()
    counts={ds:completed(ds) for ds in DATASETS}
    note(f"End {counts}")
    assert all(v == SAMPLE["n"] for v in counts.values())


if __name__=="__main__":
    main()
