"""Immutable inputs, scope, and checks shared by the online runner and offline exporter."""
from importlib.metadata import version
import os
import platform
import random
import subprocess
import uuid

from .freeze import DATASETS, DS, REPO, STUDY, filename, pilot, read, revision, sha
from .ledger import checkpoint, digest, load, summarize, totals, verify
from .settings import ATTEMPTS, MODEL, SEED, STAGES, TEMPERATURE, TIMEOUT, URL, WORKERS, body_for
from tools.flash_run.meter import now
from tools.bench_flash.audit import render, uniq
from tools.flash_eval.metrics import scope_summary

PARENT = '9993d0b93d14fc432ebb06231cfb534d4a3f5a91'


def schedule(full=False):
    manifest = read(STUDY/'manifest.json')
    assert manifest['url'] == URL and manifest['model'] == MODEL
    assert manifest['sampling_seed'] == manifest['request_seed'] == SEED and manifest['replicates'] == 1
    assert manifest['stream'] is False and manifest['temperature'] == TEMPERATURE
    assert manifest['top_chunks'] == manifest['top_triples'] == 20 and manifest['mode'] == 'plain'
    assert manifest['sub_query_cap'] == .45 and tuple(manifest['datasets']) == DATASETS
    rng, work = random.Random(SEED), {}
    for ds, meta in manifest['datasets'].items():
        assert meta['input_sha256'] == sha(filename(ds))
        if ds != DS:
            assert meta['support_sha256'] == sha(STUDY/'input'/f'{ds}_support.json')
        all_rows = read(filename(ds))
        by_id = {x['question_id']: x for x in all_rows}
        assert len(by_id) == len(all_rows) == meta['n'] == (1018 if ds == DS else 1000)
        assert all(x['question_id'] == f'{ds}_{i}' and x['index'] == i for i, x in enumerate(all_rows))
        ids = pilot(ds, all_rows, rng)
        assert ids == meta['pilot']
        work[ds] = all_rows if full else [by_id[q] for q in ids]
        assert len(work[ds]) == (meta['n'] if full else 10)
    assert len({x['question_id'] for group in work.values() for x in group}) == (4018 if full else 40)
    return work


def runtime():
    files = subprocess.check_output(['git', '-C', str(REPO), 'ls-files', 'models', 'config', 'schemas',
        'mog_telemetry.py', 'tools/flash_run', 'tools/bench_flash', 'tools/flash_eval/metrics.py',
        'tools/discovery'], text=True).splitlines()
    hashes = {f: sha(REPO/f) for f in files if f.endswith(('.yaml', '.py', '.json'))
              and not f.startswith('tools/discovery/test_') and f != 'tools/discovery/report.py'}
    deps = {k: version(k) for k in ('torch', 'transformers', 'sentence-transformers', 'scikit-learn',
                                      'openai', 'httpx', 'numpy', 'json-repair', 'threadpoolctl')}
    return dict(sha256=digest(hashes), files=hashes, versions=deps, python=platform.python_version(),
                python_hash_seed=os.environ['PYTHONHASHSEED'])


def pin():
    commit = revision()
    path = STUDY/'run.json'
    config = dict(parent=PARENT, manifest_sha256=sha(STUDY/'manifest.json'), model=MODEL, url=URL,
                  request_templates={s:body_for(s,'<PROMPT>') for s in STAGES}, replicates=1, seed=SEED,
                  timeout=TIMEOUT, max_attempts=ATTEMPTS, workers=WORKERS, mode='plain', ircot=False,
                  scope='per sub-query', entity_pct=45, triple_pct=45, top_chunks=20, top_triples=20,
                  cost_source='response.usage', runtime=runtime(), schema_version=1)
    assert config['runtime']['python_hash_seed'] == str(SEED)
    if path.exists():
        run = load(path)
        if any(run[k] != v for k, v in config.items()):
            raise RuntimeError('Changed runtime, manifest or provider. Do not mix experiments.')
        return run
    assert not any((STUDY/d).exists() for d in ('attempts', 'cases', 'sessions'))
    run = dict(config, run_id=uuid.uuid4().hex, git=commit, started=now(), cpu=platform.machine(),
               logical_cores=os.cpu_count(), cpu_affinity=sorted(os.sched_getaffinity(0)))
    checkpoint(path, run)
    return run


def check_budget(scope, meta):
    assert not scope_summary([scope])['over_cap_steps']
    sizes = meta.get('sizes', {})
    assert scope['triple_rows_scanned'] == scope['triple_index_rows_scanned'] + scope['adjacency_rows_scanned']
    assert scope['adjacency_rows_scanned'] <= scope['adjacency_row_limit'] == scope['total_triples']//100
    for kind, plural, field in [('entity','entities','entities_with_endpoints_count'),
                                ('triple','triples','eligible_triple_count')]:
        n = sizes.get(kind) or meta[plural]
        assert scope['total_'+plural] == n and scope[kind+'_row_limit'] == n*45//100
        scans = sum(x['rows'] for x in scope['index_searches'] if x['index'] == plural)
        assert scans == scope['entity_rows_scanned' if kind=='entity' else 'triple_index_rows_scanned']
        for metric, count in [('scope', scope[field]), ('scan', scope[kind+'_rows_scanned'])]:
            assert 0 <= count <= n*45//100 and scope[f'{kind}_{metric}_fraction'] == count/n


def receipt(root, call, qid, run_id):
    path = root/call['ref']
    assert path.resolve().parent == root/'attempts'/qid
    r = load(path)
    verify(r, run_id, qid)
    assert r['status'] == 'ok' and summarize(r, path, root) == call
    return r


def check_prediction(row, item, run_id, root, graph_meta):
    qid = item['question_id']
    assert row['run_id'] == run_id and row['question_id'] == qid and row['question'] == item['question']
    assert row['dataset'] == graph_meta['dataset'] and row['model'] == MODEL
    assert not row['ircotstep'] and not row['ircot_retrieval'] and row['mode'] == 'plain'
    assert 'ground_truth' not in row and 'correct' not in row
    steps, trace = row['sub_retrieval'], row['telemetry']
    n = len(steps)
    assert n == len(trace['steps']) == len(row['sub_questions']) == len(row['sub_answers']) > 0
    calls = row['requests']
    assert [(r['stage'], r['ordinal']) for r in calls] == (
        [('decompose', 1)] + [('sub_answer', j+1) for j in range(n)] + [('initial_answer', 1)])
    records = [receipt(root, c, qid, run_id) for c in calls]
    prompts = [r['body']['messages'][0]['content'] for r in records]
    assert row['online'] == totals(calls) and row['generated_answer'] == records[-1]['output'].strip()
    assert f"Question: {row['question']}\n" in prompts[0]
    docs = row['documents']
    for j, step in enumerate(steps):
        sub, ans = row['sub_questions'][j], row['sub_answers'][j]
        assert records[j+1]['output'].strip() == ans
        prev = row['sub_answers'][j-1] + ', ' if j else ''
        assert prev+sub == step['query'] == step['scope']['query'] == trace['steps'][j]['query']
        assert f"Sub-question: {sub}\n" in prompts[j+1]
        for i in range(j):
            assert f"Previous answer {i+1}: {row['sub_answers'][i]}\n" in prompts[j+1]
        check_budget(step['scope'], graph_meta)
        assert step['paths'] == 0 and step['triples'] == len(step['triple_texts']) <= 20
        assert len(step['chunks']) <= 20
        assert render(docs, step['chunks'], step['triple_texts']) in prompts[j+1]
        assert f"Sub-question {j+1}: {sub}\nSub-answer: {ans}" in prompts[-1]
    ids, triples = row['final_chunk_ids'], row['final_triples']
    assert set(docs) == {c for x in steps for c in x['chunks']}
    assert set(ids) <= set(docs) and set(triples) <= {t for x in steps for t in x['triple_texts']}
    assert len(uniq(docs[c] for c in ids)) == len(ids) == min(20, len(uniq(docs.values()))) > 0
    assert len(uniq(triples)) == len(triples) == min(20, len(uniq(t for x in steps for t in x['triple_texts']))) > 0
    assert [c['id'] for c in trace['passages'] if c['final_rank']] == ids
    assert [t['text'] for t in trace['facts'][:20]] == triples
    block = render(docs, ids, triples)
    from hashlib import sha256
    assert row['contexts'] == [dict(chunk_ids=ids, triples=triples, context_sha256=sha256(block.encode()).hexdigest())]
    assert prompts[-1].count('=== Retrieved Knowledge ===') == 1 and 'Triple Paths:\n' not in prompts[-1]
    assert f"\n{block}\n\nYou are a factual question answering assistant." in prompts[-1]
    assert prompts[-1].count(f"Original Question: {row['question']}\n") == 2
    return records


def completed(root, item, run_id, graph_meta):
    qid = item['question_id']
    folder = root/'cases'/qid
    row = load(folder/'prediction.json')
    result = load(folder/'verdict.json')
    records = check_prediction(row, item, run_id, root, graph_meta)
    assert result['prediction_sha256'] == digest(row)
    assert all(result[k] == item[k] for k in ('question_id', 'ground_truth', 'stem', 'kind'))
    record = receipt(root, result['judge_request'], qid, run_id)
    assert record['stage'] == 'judge' and record['ordinal'] == 1 and record['model'] == result['judge_model'] == MODEL
    assert record['output'] == str(result['correct'])
    assert (f"Question: {row['question']}\n        Gold Answer: {item['ground_truth']}\n"
            f"        Predicted Answer: {row['generated_answer']}\n") in record['body']['messages'][0]['content']
    calls = row['requests']+[result['judge_request']]
    return {**row, **result, 'requests': calls, 'judge': totals(calls[-1:]),
            'including_judge': totals(calls)}, records+[record]
