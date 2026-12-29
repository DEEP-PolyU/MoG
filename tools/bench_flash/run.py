"""One ordinary, full online MoG trajectory per frozen question. No reference in inference."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import copy
import fcntl
import hashlib
import os
from pathlib import Path
import threading
import traceback

from .inputs import BASE, DS, REPO, SCHEMA, STUDY, code, log, read, save, sha
from .sample import get_sample
from .index import KEY, load_graph, smoke
from tools.flash_run.graph_loader import (GraphAgenticDecomposer, MixtureOfGraphQuestionAnswerPipeline,
                                           threadpool_limits)
from tools.flash_run.meter import (HERE, MODEL, OPTIONS, STOP, Meter, add_usage, log_event,
                                   now, save as checkpoint)
from tools.flash_run.model_check import connect
from tools.flash_eval.metrics import scope_summary

JOBS = 6
LOCK = threading.RLock()


def record_path(qid):
    return STUDY / 'cases' / qid / 'plain.json'


def trace(parts):
    out = []
    for j,step in enumerate(parts,1):
        scope = step['search_scope']
        assert len(step['retrieved_chunks']) <= 20
        out.append(dict(step=j,query=scope['query'],chunks=step['retrieved_chunks'],
                        experts=step['activated_experts'],triples=len(step['retrieved_triples']),
                        paths=len(step['retrieved_triple_paths']),triple_texts=step['retrieved_triples'],scope=scope))
    assert not scope_summary([t['scope'] for t in out])['over_cap_steps']
    return out


def infer(graph, met, question, *, dataset=DS, schema=SCHEMA):
    dec = GraphAgenticDecomposer.__new__(GraphAgenticDecomposer)
    dec.config, dec.dataset_name, dec.llm_client = graph.config, dataset, met
    pipe = MixtureOfGraphQuestionAnswerPipeline.__new__(MixtureOfGraphQuestionAnswerPipeline)
    pipe.config, pipe.llm_client = copy.copy(graph.config), met
    pipe.config.retrieval = copy.copy(graph.config.retrieval)
    met.phase = 'decompose'
    sub = dec.question_decomposition(question, str(schema))
    if met.error:
        raise met.error
    assert len(met.calls) == 1 and sub
    met.phase = 'sub_answer'
    answers, parts, *_ = pipe.iterative_subquestions_processing(graph, sub, 20, question, KEY)
    assert len(answers) == len(parts) == len(sub) and len(met.calls) == 1 + len(sub)
    bundle = {k:[v for p in parts for v in p[k]] for k in (
        'activated_experts', 'retrieved_chunks', 'retrieved_chunk_contents',
        'retrieved_triples', 'retrieved_triple_paths')}
    steps = trace(parts)
    contexts = []
    met.phase = 'final'
    answer, extra, n_steps, _, ids = pipe.final_query_processing(
        graph, answers, question, 20, bundle, KEY, context_trace=contexts,
        per_step_chunk_ids=[p['retrieved_chunks'] for p in parts])
    assert not extra and n_steps == 0 and len(contexts) == 1 and ids == contexts[0]['chunk_ids']
    assert met.calls[-1]['stage'] == 'initial_answer'
    reasoning = met.calls[-1]['reasoning_tokens']
    assert reasoning is None or reasoning > 0
    assert len(met.calls) == 2 + len(sub) and answer.strip()
    triples = contexts[0]['triples']
    chunks = [graph.chunk_id2text[c] for c in ids]
    for selected, source in ((chunks,bundle['retrieved_chunk_contents']), (triples,bundle['retrieved_triples'])):
        def unique(values):
            return {' '.join(t.split()) for t in values if t.strip()}
        assert len(unique(selected)) == len(selected) == min(20, len(unique(source))) > 0
    assert set(ids) <= set(bundle['retrieved_chunks']) and set(triples) <= set(bundle['retrieved_triples'])
    text = pipe.combine_retrieved_chunks_and_triples(chunks, triples, ())
    contexts[0]['context_sha256'] = hashlib.sha256(text.encode()).hexdigest()
    return dict(dataset=dataset, question_id=met.qid, mode='plain', question=question, generated_answer=answer,
                sub_questions=sub, sub_answers=[a['answer'] for a in answers], sub_retrieval=steps,
                ircotstep=n_steps, ircot_retrieval=[], final_chunk_ids=ids, contexts=contexts,
                final_triples=triples, online=add_usage(met.calls))


def process(item, graph, client):
    qid = item['question_id']
    path = record_path(qid)
    if path.is_file() or STOP.is_set():
        return
    met = Meter(client, qid)
    row = infer(graph, met, item['question'])
    met.phase = 'judge'
    verdict = met.eval(row['question'], item['ground_truth'], row['generated_answer'])
    assert verdict in ('0','1')
    row.update(kind=item['kind'],stem=item['stem'],ground_truth=item['ground_truth'],correct=int(verdict),
               requests=list(met.calls),model=MODEL,judge_model=MODEL,judge=add_usage(met.calls[-1:]),
               including_judge=add_usage(met.calls),completed_at=now())
    checkpoint(path,row)
    log('Verified',qid,'steps',len(row['sub_questions']),'context',len(row['final_chunk_ids']),len(row['final_triples']))


def run(items, graph, client):
    encode = graph.qa_encoder.encode
    def safe_encode(*args,**kwargs):
        with LOCK:
            return encode(*args,**kwargs)
    graph.qa_encoder.encode = safe_encode
    pending = [x for x in items if not record_path(x['question_id']).is_file()]
    if not pending:
        return
    process(pending[0], graph, client)
    log('First full trajectory verified, starting concurrent calls')
    failed = []
    with ThreadPoolExecutor(max_workers=JOBS) as pool:
        jobs = {pool.submit(process,item,graph,client):item for item in pending[1:]}
        for future in as_completed(jobs):
            try:
                future.result()
            except Exception as exc:
                item = jobs[future]
                failed.append(item)
                tb = traceback.extract_tb(exc.__traceback__)
                log_event('errors.jsonl',dict(qid=item['question_id'],kind=type(exc).__name__,
                          locations=[f'{Path(t.filename).name}:{t.lineno}' for t in tb]))
                log('Error', item['question_id'], type(exc).__name__,tb[-1].name,tb[-1].lineno)
                if STOP.is_set() or len(failed) >= 4:
                    STOP.set()
                    break
    if STOP.is_set():
        raise RuntimeError('Service or repeated errors')
    for item in failed:
        process(item,graph,client)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--online',action='store_true',help='Run the frozen 50 using the configured Flash API')
    args = parser.parse_args()
    os.umask(0o077)
    assert os.getenv('PYTHONHASHSEED') == '2990' and STUDY == HERE and __debug__
    lock = (STUDY/'.run.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    git = code()
    sample = read(STUDY/'sample.json')
    freeze = read(STUDY/'sample_freeze.json')
    assert sha(STUDY/'sample.json') == freeze['sample_sha256'] and sample == get_sample()
    assert sha(REPO/'tools/bench_flash/sample.py') == freeze['script_sha256']
    assert MODEL == 'deepseek-v4.1-flash-1017'
    with threadpool_limits(limits=1):
        graph, meta = load_graph()
        save(STUDY/'graph_inputs.json',meta)
        smoke_result = smoke(graph)
        save(STUDY/'offline_smoke.json',smoke_result)
        if not args.online:
            return
        manifest = dict(git=BASE, runner_git=git,options=OPTIONS, sample_sha256=freeze['sample_sha256'],
                        graph_inputs_sha256=sha(STUDY/'graph_inputs.json'), final_top_k=20,final_triple_top_k=20,
                        entity_pct=45,triple_pct=45,ircot_max=0,mode='plain',thinking='initial_answer only',
                        concurrency=JOBS,cache='exact request + stage + ordinal within question',
                        judge='MoG LLMCompletionCall.eval',token_source='API response.usage')
        save(STUDY/'run.json',manifest)
        log('Starting strict 20 + 20, ordinary Flash', git)
        with connect() as client:
            run(sample['items'],graph,client)
    complete = sum(record_path(x['question_id']).is_file() for x in sample['items'])
    log('Completed',complete,'/',sample['n'])
    assert complete == sample['n']


if __name__ == '__main__':
    main()
