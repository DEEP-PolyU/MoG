"""Paid work requires --online. The default scope is strictly ten frozen IDs per dataset."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import fcntl
import gc
import os
from pathlib import Path
import random
import signal
import threading
import time
import traceback
import uuid

from mog_telemetry import capture
from .freeze import STUDY, log, read
from .ledger import DiscoveryMeter, checkpoint, digest, load
from .preflight import checked_graph
from .protocol import check_prediction, completed, pin, schedule
from .settings import MODEL, SEED, WORKERS, connect
from tools.bench_flash.run import infer
from tools.flash_run.graph_loader import np, threadpool_limits, torch
from tools.flash_run.meter import STOP, now


def process(item, graph, schema, client, run_id, session, meta, queued, retry_uncertain=False, root=STUDY):
    qid, ds = item['question_id'], meta['dataset']
    case = root/'cases'/qid
    prediction, verdict = case/'prediction.json', case/'verdict.json'
    if verdict.exists():
        completed(root, item, run_id, meta)
        return
    if STOP.is_set():
        raise RuntimeError('Paused')
    met = DiscoveryMeter(client, qid, root, run_id, session, retry_uncertain=retry_uncertain)
    start = time.monotonic()
    started = now()
    resumed = prediction.exists()
    if resumed:
        row = load(prediction)
        check_prediction(row, item, run_id, root, meta)
    else:
        with capture() as trace:
            row = infer(graph, met, item['question'], dataset=ds, schema=schema)
        ids = dict.fromkeys(c for s in row['sub_retrieval'] for c in s['chunks'])
        row.update(run_id=run_id, generation_session=session, started=started, predicted=now(),
                   model=MODEL, requests=met.calls.copy(), telemetry=trace, queue_s=start-queued,
                   online_s=(met.finished or time.monotonic())-start, restored_calls=met.reused.copy(),
                   documents={cid:graph.chunk_id2text[cid] for cid in ids})
        checkpoint(prediction, row)
        check_prediction(row, item, run_id, root, meta)
    # References enter only after a durable, verified prediction exists.
    met.phase = 'judge'
    judge_start = time.monotonic()
    value = met.eval(item['question'], item['ground_truth'], row['generated_answer'])
    assert value in ('0', '1')
    result = dict(prediction_sha256=digest(row), question_id=qid, ground_truth=item['ground_truth'],
                  stem=item['stem'], kind=item['kind'], correct=int(value), judge_model=MODEL,
                  judge_request=met.calls[-1], judge_s=time.monotonic()-judge_start,
                  judge_session=session, restored_prediction=resumed, restored_judge=met.calls[-1]['key'] in met.reused,
                  completed_at=now(), active_s=time.monotonic()-start)
    checkpoint(verdict, result)
    completed(root, item, run_id, meta)
    log('verified', qid, 'sub', len(row['sub_questions']), 'final', len(row['final_chunk_ids']),
        len(row['final_triples']), 'online tokens', row['online']['total_tokens'], 's', round(row['online_s'], 2))


def pending_for(items, run_id, meta):
    pending = []
    for item in items:
        folder = STUDY/'cases'/item['question_id']
        if (folder/'verdict.json').is_file():
            completed(STUDY, item, run_id, meta)
        else:
            if (folder/'prediction.json').exists():
                check_prediction(load(folder/'prediction.json'), item, run_id, STUDY, meta)
            pending.append(item)
    return pending


def run_group(ds, items, meta, client, run_id, session, state, retry_uncertain):
    rec = dict(dataset=ds, ids=[x['question_id'] for x in items], started=now(), load_s=0, active_s=0)
    state['groups'].append(rec)
    save_session(state)
    graph = schema = None
    if any(not (STUDY/'cases'/x['question_id']/'prediction.json').exists() for x in items):
        start = time.monotonic()
        graph, schema = checked_graph(ds)
        enc, lock = graph.qa_encoder.encode, threading.RLock()
        def safe_encode(*args, **kwargs):
            with lock:
                return enc(*args, **kwargs)
        graph.qa_encoder.encode = safe_encode
        rec['load_s'] = time.monotonic()-start
    log(ds, 'remaining', len(items), 'loaded in', round(rec['load_s'], 2), 's')
    def handle(item, queued):
        try:
            process(item, graph, schema, client, run_id, session, meta, queued, retry_uncertain)
        except Exception:
            STOP.set()
            raise
    start = time.monotonic()
    rec.update(ready=now(), workers=WORKERS)
    save_session(state)
    count = 0
    try:
        handle(items[0], time.monotonic())
        count = 1
        # Only submit the next question as a worker becomes available.
        waiting = iter(items[1:])
        with ThreadPoolExecutor(max_workers=WORKERS) as pool:
            jobs = {}
            while not STOP.is_set():
                while len(jobs) < WORKERS:
                    item = next(waiting, None)
                    if item is None:
                        break
                    jobs[pool.submit(handle, item, time.monotonic())] = item['question_id']
                if not jobs:
                    break
                done = next(as_completed(jobs))
                del jobs[done]
                done.result()
                count += 1
                if count % 100 == 0:
                    seconds = time.monotonic()-start
                    log(ds, count, '/', len(items), 'q/min', round(60*count/seconds, 2),
                        'ETA s', round(seconds*(len(items)-count)/count))
                    rec.update(completed=count, active_s=seconds)
                    save_session(state)
            for job in jobs:
                job.result()
        if STOP.is_set() or count != len(items):
            raise RuntimeError('Interrupted')
    finally:
        rec.update(active_s=time.monotonic()-start, ended=now(),
                   completed=sum((STUDY/'cases'/q/'verdict.json').is_file() for q in rec['ids']))
        save_session(state)
    log(ds, 'verified', rec['completed'], 'active s', round(rec['active_s'], 2))


def save_session(state):
    checkpoint(STUDY/'sessions'/(state['session']+'.json'), state)


def run(args):
    work = schedule(args.extend_to_all)
    allowed = {x['question_id'] for group in work.values() for x in group}
    for d in ('attempts', 'cases'):
        assert all(p.name in allowed for p in (STUDY/d).glob('*') if p.is_dir())
    meta = read(STUDY/'manifest.json')['datasets']
    if not args.online and not (STUDY/'run.json').exists():
        log('Frozen scope verified offline', {k:len(v) for k,v in work.items()})
        return
    run = pin()
    rid = run['run_id']
    pending = {ds: pending_for(rows, rid, meta[ds]['graph']) for ds, rows in work.items()}
    log('plan', len(allowed), 'pending', {k:len(v) for k,v in pending.items()})
    if not args.online or not any(pending.values()):
        log('No network calls')
        return
    if not args.retry_uncertain:
        for p in (STUDY/'attempts').glob('*/*.json'):
            if load(p)['status'] == 'pending':
                raise RuntimeError('Uncertain in-flight attempt. Inspect the receipt before retrying.')
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: STOP.set())
    session = uuid.uuid4().hex
    state = dict(run_id=rid, session=session, started=now(), groups=[], scope=len(allowed),
                 retry_uncertain=args.retry_uncertain, status='running')
    save_session(state)
    started = time.monotonic()
    try:
        with threadpool_limits(limits=1), connect() as client:
            for ds, items in pending.items():
                if items:
                    run_group(ds, items, meta[ds]['graph'], client, rid, session, state, args.retry_uncertain)
                    gc.collect()
        assert not any(pending_for(items, rid, meta[ds]['graph']) for ds, items in work.items())
        state['status'] = 'complete'
        log('Verified unique completed questions', len(allowed))
    except BaseException as exc:
        state.update(status='paused', error=type(exc).__name__,
                     locations=[f'{Path(t.filename).name}:{t.lineno}' for t in traceback.extract_tb(exc.__traceback__)])
        log('Paused', state['error'], state['locations'])
        raise SystemExit(1) from None
    finally:
        state.update(ended=now(), wall_s=time.monotonic()-started)
        save_session(state)


def main():
    if not __debug__:
        raise RuntimeError('Keep validation enabled')
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--online', action='store_true')
    parser.add_argument('--extend-to-all', action='store_true', help='Explicitly expand the frozen pilot to the full population')
    parser.add_argument('--retry-uncertain', action='store_true', help='Allow a reviewed in-flight request to be retried')
    args = parser.parse_args()
    with (STUDY/'.run.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args)


if __name__ == '__main__':
    main()
