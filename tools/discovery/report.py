"""Read-only aggregation of a single-run study, including partial and rejected receipts."""
import argparse
from collections import Counter, defaultdict
from contextlib import ExitStack
import csv
import fcntl
import hashlib
import json
from math import sqrt
import os
from pathlib import Path
from statistics import mean

from .freeze import DS, STUDY, read, sha
from .ledger import load, totals, verify
from .metrics import breakdown, scored
from .protocol import completed, runtime, schedule
from .settings import MODEL, SEED, STAGES, URL
from tools.flash_eval.metrics import evidence_metrics, evidence_summary, scope_summary
from tools.flash_run.meter import PRICES


def csv_file(path, rows, fallback=()):
    columns = list(dict.fromkeys(k for r in rows for k in r)) or list(fallback)
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def json_file(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False)+'\n')


def stats(values):
    x = sorted(v for v in values if v is not None)
    if not x:
        return {}
    def quantile(p):
        u = p*(len(x)-1)
        j = int(u)
        return x[j]+(u-j)*(x[min(j+1,len(x)-1)]-x[j])
    return dict(mean=mean(x), p50=quantile(.5), p95=quantile(.95), p99=quantile(.99), maximum=max(x))


def wilson(n, k):
    z = 1.95996398454
    center = (k+z*z/2)/(n+z*z)
    spread = z*sqrt(k*(1-k/n)+z*z/4)/(n+z*z)
    return [100*(center-spread),100*(center+spread)]


def route_and_evidence(row, gold, write):
    ds, qid = row['dataset'], row['question_id']
    base = dict(dataset=ds, question_id=qid)
    trace, parts, calls = row['telemetry'], row['sub_retrieval'], row['requests']
    pool, origins, groups_seen = set(), defaultdict(list), set()
    steps = []
    for i, (part, detail) in enumerate(zip(parts, trace['steps'], strict=True)):
        step = dict(**base, step=i+1)
        pool.update(part['chunks'])
        seen = {j for j, group in enumerate(gold or []) if pool.intersection(group)}
        call = calls[i+1]
        times = detail['seconds']
        write('steps', dict(**step, sub_question=row['sub_questions'][i], query=part['query'],
            previous_answer=row['sub_answers'][i-1] if i else None, answer=row['sub_answers'][i],
            times_s=times, sub_answer_call=call, chunks=part['chunks'], triple_texts=part['triple_texts'],
            support_groups_added=sorted(seen-groups_seen) if gold else None,
            cumulative_support_groups=len(seen) if gold else None))
        groups_seen = seen
        write('routing',dict(**step, scope=part['scope'], activated_experts=part['experts'],
              **{k:detail[k] for k in ('matched_entities','ranked_shards','skipped','entity_hits','triple_hits')}))
        steps.append(dict(step=i+1, chunks=part['chunks'], triples=part['triple_texts'],
                          chunk_ranking=detail['chunk_ranking'], triple_ranking=detail['top_triples']))
        for rank, t in enumerate(part['triple_texts'],1):
            origins[' '.join(t.split())].append([i+1,rank])
    facts = [dict(f, sources=origins[' '.join(f['text'].split())], rank=j, final_rank=j if j <= 20 else None,
                  reason='original_order' if j<=20 else 'outside_top_k') for j,f in enumerate(trace['facts'],1)]
    assert all(f['sources'] for f in facts) and len(facts)==len(origins)
    hits = evidence_metrics(row['final_chunk_ids'], pool, gold) if gold else {}
    write('evidence',dict(**base, steps=steps, candidate_documents=row['documents'],
            raw_chunks=sum(len(p['chunks']) for p in parts), unique_chunks=len(trace['passages']),
            raw_triples=sum(len(p['triple_texts']) for p in parts), unique_triples=len(facts),
            chunk_decisions=trace['passages'], triple_decisions=facts, final_context=row['contexts'][0],
            gold_groups=gold, coverage=hits))
    return hits


def export_question(row, records, gold, write, attempts):
    scores = scored(row)
    calls = row['requests']
    trace = row['telemetry']
    ev = route_and_evidence(row, gold, write)
    scopes = [step['scope'] for step in row['sub_retrieval']]
    budget = scope_summary(scopes)
    keep = ('question_id','dataset','stem','question','kind','generated_answer','ground_truth','correct',
            'sub_questions','sub_answers','mode','model','judge_model','started','predicted','completed_at',
            'final_chunk_ids','final_triples','online','judge','including_judge','requests','run_id')
    info = {k:row[k] for k in keep}
    info.update(decomposition=trace['decomposition'], raw_decomposition=records[0]['visible'],
                judge_output=records[-1]['visible'],scores=scores, status='complete')
    write('questions', info)
    write(row['dataset']+'_results',info)
    timing = dict(online_s=row['online_s'], judge_s=row['judge_s'], queue_s=row['queue_s'],
                  rerank_s=trace['rerank_seconds'], active_s=row['active_s'] if not row['restored_prediction'] else None)
    for k in trace['steps'][0]['seconds']:
        timing[k+'_s'] = sum(s['seconds'][k] for s in trace['steps'])
    other = {}
    for stage in STAGES:
        sub = [r for r in calls if r['stage']==stage]
        timing[stage+'_http_s'] = sum(r['seconds'] for r in sub)
        for k, val in totals(sub).items():
            other[stage+'_'+k] = val
    timing['online_http_s'] = sum(t['seconds'] for t in calls[:-1])
    timing['online_backoff_s'] = sum(t.get('backoff_s',0) for t in attempts if t['stage']!='judge')
    timing['judge_backoff_s'] = sum(t.get('backoff_s',0) for t in attempts if t['stage']=='judge')
    timing['online_retry_http_s'] = sum(t.get('seconds',0) for t in attempts if t['stage']!='judge' and t['status']!='ok')
    timing['online_other_s'] = timing['online_s']-sum(timing[k] for k in (
        'online_http_s','retrieval_s','rerank_s','online_backoff_s','online_retry_http_s'))
    retry = len(attempts)-len(calls)
    resumed = bool(row['restored_calls'] or row['restored_prediction'] or row['restored_judge'])
    if resumed:
        timing['online_other_s'] = None
    context = row['contexts'][0]
    nc, nt = len(context['chunk_ids']), len(context['triples'])
    reason = ('correct' if row['correct'] else 'unannotated' if not ev else 'full_support_wrong_answer'
              if ev['full'] else 'lost_in_selection' if ev['cutoff_loss'] else 'missing_from_pool')
    flat = dict(**scores, n_sub=len(row['sub_questions']), fallback=int(trace['decomposition']['fallback']),
                chunks_final=nc, triples_final=nt, strict_20x20=int(nc==nt==20), pool_distinct_chunks=len(trace['passages']),
                pool_distinct_triples=len(trace['facts']), error_group=reason, **row['online'],
                including_judge_tokens=row['including_judge']['total_tokens'], logical_calls=len(calls),
                resumed=int(resumed), extra_attempts=retry,
                n_429=sum(r.get('http_status')==429 for r in attempts), **ev, **timing, **other,
                **{k:v for k,v in budget.items() if k.endswith('max_pct') or k=='over_cap_steps'})
    return flat, scopes, ev


def compact_attempt(record, file, ds):
    r = {k:v for k,v in record.items() if k not in ('body','visible','output')}
    content = record['body']['messages'][0]['content']
    return dict(r, dataset=ds, request_ref=str(file.relative_to(STUDY)),
                prompt_sha256=hashlib.sha256(content.encode()).hexdigest(),
                options={k:v for k,v in record['body'].items() if k!='messages'})


def aggregate(ds, flat, attempts, windows, scopes, evs, answer_rows, planned):
    n = len(flat)
    active = sum(w['active_s'] for w in windows)
    known = [r['usage'] for r in attempts if r.get('usage') and isinstance(r['usage'].get('total_tokens'),int)]
    timing = dict(graph_load_s=sum(w['load_s'] for w in windows), active_wall_s=active,
                  q_per_minute=n*60/active if active else None,
                  attempts_per_minute=len(attempts)*60/active if active else None)
    count = Counter(x['status'] for x in attempts)
    audit = dict(attempts=len(attempts), ok=count['ok'], failed=count['error'], rejected=count['rejected'],
                 pending=count['pending'], unknown_usage=len(attempts)-len(known),
                 attempted_known_tokens=sum(r['total_tokens'] for r in known),
                 timeouts=sum(x.get('error')=='APITimeoutError' for x in attempts),
                 http_429=sum(x.get('http_status')==429 for x in attempts),
                 http_5xx=sum(500 <= (x.get('http_status') or 0) < 600 for x in attempts))
    for k in ('timeouts','http_429','http_5xx'):
        audit[k+'_pct'] = 100*audit[k]/len(attempts) if attempts else None
    summary = dict(dataset=ds, planned=planned, available=n, **timing, **audit)
    if not n:
        return summary
    qa = breakdown(answer_rows)
    scores = qa['overall']
    ci = wilson(n,scores['correct'])
    distributions = {k: stats([x[k] for x in flat]) for k in flat[0] if k.endswith('_s') or
                     k in (*PRICES,'including_judge_tokens','n_sub','judge_total_tokens','logical_calls')}
    summary.update(**scores, wilson_low=ci[0], wilson_high=ci[1], **scope_summary(scopes))
    if evs:
        summary.update(evidence_summary(evs))
    for k in ('strict_20x20','fallback','resumed','extra_attempts','logical_calls'):
        summary[k] = sum(x[k] for x in flat)
    for k, data in distributions.items():
        for suffix in ('mean','p50','p95','p99'):
            summary[k+'_'+suffix] = data.get(suffix)
    for k in ('total_tokens','prompt_tokens','completion_tokens','judge_total_tokens','including_judge_tokens'):
        summary[k+'_sum'] = sum(x[k] for x in flat)
    return {**summary, 'by_type':qa['by_type']}


def write_outputs(path, full, run, work, sessions, write):
    meta = read(STUDY/'manifest.json')['datasets']
    missing, flat, errors, all_attempts, stages, groups, summaries, by_type = [], [], [], [], [], [], [], []
    all_ids = {x['question_id'] for rows in work.values() for x in rows}
    valid_receipts = set()
    for d in ('cases','attempts'):
        assert all(p.name in all_ids for p in (STUDY/d).glob('*') if p.is_dir())
    for ds, items in work.items():
        support = read(STUDY/'input'/f'{ds}_support.json') if ds!=DS else {}
        rows, scores, attempts, scopes, evs = [], [], [], [], []
        windows = [x for session in sessions for x in session['groups'] if x['dataset']==ds]
        for item in items:
            q = item['question_id']
            logs = []
            for p in sorted((STUDY/'attempts'/q).glob('*.json')):
                r = load(p)
                verify(r,run['run_id'],q)
                logs.append(compact_attempt(r,p,ds))
            attempts.extend(logs)
            location = STUDY/'cases'/q
            if not (location/'verdict.json').is_file():
                missing.append(dict(dataset=ds,question_id=q,prediction=(location/'prediction.json').is_file()))
                continue
            row, records = completed(STUDY,item,run['run_id'],meta[ds]['graph'])
            assert {r['receipt'] for r in logs if r['status']=='ok'} == {r['receipt'] for r in records}
            for r in records:
                assert r['receipt'] not in valid_receipts
                valid_receipts.add(r['receipt'])
            metrics, parts, coverage = export_question(row,records,support.get(q),write,logs)
            rows.append(metrics)
            scopes.extend(parts)
            if ds != DS:
                assert coverage
                evs.append(coverage)
            if not row['correct'] or not metrics['strict_20x20'] or metrics['fallback']:
                errors.append(dict(dataset=ds,question_id=q,reason=metrics['error_group'],
                         strict_20x20=metrics['strict_20x20'],fallback=metrics['fallback'],
                         prediction=row['generated_answer'],gold=row['ground_truth']))
            scores.append({k:row[k] for k in ('question_id','dataset','kind','generated_answer','ground_truth','correct')})
        summary = aggregate(ds,rows,attempts,windows,scopes,evs,scores,len(items))
        for k, values in summary.pop('by_type',{}).items():
            by_type.append(dict(dataset=ds,kind=k,**values))
        summaries.append(summary)
        flat.extend(rows)
        all_attempts.extend(attempts)
        for stage in STAGES:
            valid = [r for r in attempts if r['stage']==stage and r['status']=='ok' and r['receipt'] in valid_receipts]
            if valid:
                latency = stats([r['seconds'] for r in valid])
                stages.append(dict(dataset=ds, stage=stage, calls=len(valid), questions=len(rows),
                    **totals([r['usage'] for r in valid]), tokens_per_question=sum(r['usage']['total_tokens'] for r in valid)/len(rows),
                    **{'http_s_'+k:v for k,v in latency.items()}))
        for field in ('n_sub','kind','acc'):
            for v in sorted({r[field] for r in rows}):
                part=[r for r in rows if r[field]==v]
                groups.append(dict(dataset=ds,group_by=field,value=v,n=len(part),correct=sum(t['acc'] for t in part),
                             **{k:mean(t[k] for t in part) for k in ('total_tokens','online_s','n_sub')}))
    targets = {'hotpot':(86.7,73.6,51.1,68.6,95.4),'2wiki':(85.7,83.2,62.4,74.0,95.4),
               'musique':(66.,54.1,37.4,54.7,88.7),'graphrag-bench':(84.3,80.5,57.6,74.1,None)}
    comparisons = []
    for summary in summaries:
        ds = summary['dataset']
        for key, reference in zip(('acc_pct','match_pct','em_pct','f1_pct','recall_micro_pct'),targets[ds],strict=True):
            value = summary.get(key)
            if value is not None and reference is not None:
                delta = round(value-reference,6)
                comparisons.append(dict(dataset=ds,metric=key,pct=value,reference_pct=reference,delta_pp=delta,
                       interpretation='pilot_only' if not full or missing else
                       ('met' if delta >= 0 else 'within_1.5pp' if delta >= -1.5 else 'below')))
    csv_file(path/'reference.csv',comparisons)
    for r in sorted(all_attempts,key=lambda x:x['started']):
        write('calls',r)
    csv_file(path/'per_question.csv',flat)
    csv_file(path/'api_errors.csv',[{k:r.get(k) for k in ('dataset','qid','stage','ordinal','status','attempt',
                        'http_status','error','seconds','backoff_s','started','request_ref')} for r in all_attempts
                        if r['status']!='ok'],('dataset','qid','stage','status','error'))
    csv_file(path/'errors.csv',errors,('dataset','question_id','reason'))
    csv_file(path/'summary.csv',summaries)
    csv_file(path/'by_type.csv',by_type)
    csv_file(path/'stages.csv',stages)
    csv_file(path/'groups.csv',groups)
    csv_file(path/'missing.csv',missing,('dataset','question_id','prediction'))
    present = [r for r in all_attempts if r['status']=='ok']
    if not missing:
        assert len(valid_receipts)==len(present)==sum(x['logical_calls'] for x in flat)
        assert sum(r['usage']['total_tokens'] for r in present)==sum(r['including_judge_tokens'] for r in flat)
    proof = dict(run_id=run['run_id'], git=run['git'], model=MODEL, url=URL, seed=SEED, replicates=1,
                 scope='population' if full else 'pilot', planned=len(all_ids), valid=len(flat),
                 missing=missing, all_planned_complete=not missing, attempts=len(all_attempts),
                 provider_ids=len({r['id'] for r in present}), unique_completed_receipts=len(valid_receipts),
                 online_tokens=sum(x['total_tokens'] for x in flat),
                 judge_tokens=sum(x['judge_total_tokens'] for x in flat),
                 attempted_known_tokens=sum(r['attempted_known_tokens'] for r in summaries),
                 unknown_usage=sum(r['unknown_usage'] for r in summaries), sessions=sessions, datasets=summaries)
    json_file(path/'audit.json',proof)
    return proof


def export(path, full):
    run = load(STUDY/'run.json')
    assert run['manifest_sha256']==sha(STUDY/'manifest.json') and run['runtime']==runtime()
    assert run['model']==MODEL and run['url']==URL and run['seed']==SEED
    sessions = sorted([load(p) for p in (STUDY/'sessions').glob('*.json')], key=lambda r:r['started'])
    assert all(r['run_id']==run['run_id'] for r in sessions)
    work = schedule(full)
    path.mkdir(exist_ok=False,parents=True)
    with ExitStack() as stack:
        output = {}
        def write(name,row):
            if name not in output:
                output[name] = stack.enter_context((path/(name+'.jsonl')).open('w', encoding='utf-8'))
            print(json.dumps(row,ensure_ascii=False,allow_nan=False),file=output[name])
        proof = write_outputs(path,full,run,work,sessions,write)
    print('Verified',proof['valid'],'of',proof['planned'],'questions;',proof['attempts'],'attempts')
    return proof


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Keep validation enabled')
    os.umask(0o077)
    parser = argparse.ArgumentParser(allow_abbrev=False, description=__doc__)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--population',action='store_true')
    args = parser.parse_args()
    with (STUDY/'.run.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_SH|fcntl.LOCK_NB)
        export(args.out,args.population)
