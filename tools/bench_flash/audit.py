"""Check saved evidence, API bodies, budget arithmetic and counts without any API calls."""
from collections import Counter
import hashlib
import json
import os

from .inputs import BASE, DS, INDEX, SIZES, STUDY, log, read, save, sha
from .sample import get_sample
from tools.flash_eval.metrics import SCOPE, count_tokens, scope_summary


def digest(payload):
    return hashlib.sha256(payload).hexdigest()


def render(docs, ids, triples):
    return ('=== Retrieved Knowledge ===\nTriples:\n'+', '.join(triples)+'\nChunks:' +
            ''.join(f'\nChunk {i}: {docs[k]}' for i,k in enumerate(ids,1)))


def check_scope(s):
    assert s['budget_unit'] == 'sub_query'
    assert s['triple_rows_scanned'] == s['adjacency_rows_scanned'] + s['triple_index_rows_scanned']
    for kind, scope in [('entity','entities_with_endpoints_count'),('triple','eligible_triple_count')]:
        n = SIZES[kind]
        assert s['total_entities' if kind=='entity' else 'total_triples'] == n
        limit = n*45//100
        assert s[kind+'_row_limit'] == limit
        for name,count in [('scan',s[kind+'_rows_scanned']),('scope',s[scope])]:
            assert 0 <= count <= limit
            assert s[kind+'_'+name+'_fraction'] == count/n
    assert all(s[f] <= .45 for f in SCOPE)


def request(qid, rec, options):
    p = (STUDY / rec['ref']).resolve()
    assert p.parent == STUDY / 'calls' / qid
    saved = read(p)
    thinking = saved['stage'] == 'initial_answer'
    body = {**options, 'messages':[{'role':'user','content':saved['prompt']}]}
    if thinking:
        body['extra_body'] = {'thinking':{'type':'enabled'}}
    assert saved['key'] == digest(json.dumps(body,ensure_ascii=False,sort_keys=True).encode())
    assert all(saved[k] == rec[k] for k in ('key','stage','ordinal'))
    assert saved['model'] == options['model'] and saved['qid'] == qid
    assert saved['id'] and saved['finish'] == 'stop' and saved['output']
    assert 'reused_from' not in saved
    assert (saved['usage']['reasoning_tokens']>0) == thinking
    assert all(rec[k]==v for k,v in saved['usage'].items())
    for k in ('prompt_tokens','completion_tokens','total_tokens'):
        assert saved['raw_usage'][k] == rec[k]
    return saved


def uniq(texts):
    return {' '.join(t.split()) for t in texts if t.split()}


def audit():
    os.umask(0o077)
    config = read(STUDY/'run.json')
    inputs = read(STUDY/'graph_inputs.json')
    spec = read(STUDY/'sample.json')
    assert config['git'] == BASE and config['sample_sha256'] == sha(STUDY/'sample.json')
    assert sha(STUDY/'graph_inputs.json') == config['graph_inputs_sha256']
    assert inputs['index_sha256'] == sha(INDEX/'index.json')
    assert config['options'] == dict(model='deepseek-v4.1-flash-1017',temperature=.3,extra_body={'thinking':{'type':'disabled'}})
    assert spec == get_sample() and config['final_top_k'] == config['final_triple_top_k'] == 20
    assert sha(INDEX/'chunk.rows.jsonl') == read(INDEX/'sources.json')['rows']['chunk']['sha256']
    with (INDEX/'chunk.rows.jsonl').open() as stream:
        docs = dict(json.loads(line) for line in stream)
    ids_seen, prompts, scopes, predictions = set(),Counter(),[],[]
    for item in spec['items']:
        qid = item['question_id']
        r = read(STUDY/'cases'/qid/'plain.json')
        assert all(r[k]==item[k] for k in ('kind','question_id','stem','question','ground_truth'))
        assert r['dataset']==DS and r['mode']=='plain' and not r['ircotstep'] and not r['ircot_retrieval']
        assert r['model']==r['judge_model']==config['options']['model']
        raw = [request(qid,req,config['options']) for req in r['requests']]
        for record in raw:
            assert record['id'] not in ids_seen
            ids_seen.add(record['id'])
            prompts[record['stage']] += 1
        parts = r['sub_retrieval']
        assert [x['stage'] for x in raw] == ['decompose']+['sub_answer']*len(parts)+['initial_answer','judge']
        assert f"Question: {item['question']}\n" in raw[0]['prompt']
        assert [t['output'].strip() for t in raw[1:-2]]==r['sub_answers']
        assert raw[-2]['output'].strip()==r['generated_answer'] and raw[-1]['output']==str(r['correct'])
        assert f"Question: {r['question']}\n        Gold Answer: {r['ground_truth']}\n        Predicted Answer: {r['generated_answer']}\n" in raw[-1]['prompt']
        assert len(parts) == len(r['sub_questions']) == len(r['sub_answers']) > 0
        for j,p in enumerate(parts):
            q = r['sub_questions'][j]
            assert p['query']==p['scope']['query']==(r['sub_answers'][j-1]+', ' if j else '')+q
            assert p['paths']==0 and p['triples']==len(p['triple_texts'])<=20 and len(p['chunks'])<=20
            assert render(docs,p['chunks'],p['triple_texts']) in raw[j+1]['prompt']
            check_scope(p['scope'])
            scopes.append(p['scope'])
        ids, triples = r['final_chunk_ids'],r['final_triples']
        pool_c = set(c for p in parts for c in p['chunks'])
        pool_t = set(t for p in parts for t in p['triple_texts'])
        assert set(ids)<=pool_c and set(triples)<=pool_t
        nc,nt = len(uniq(docs[c] for c in pool_c)),len(uniq(pool_t))
        assert len(ids) == len(uniq(docs[c] for c in ids)) == min(20,nc) > 0
        assert len(triples) == len(uniq(triples)) == min(20,nt) > 0
        block = render(docs,ids,triples)
        assert r['contexts']==[dict(chunk_ids=ids,triples=triples,context_sha256=digest(block.encode()))]
        final = raw[-2]['prompt']
        assert final.count('=== Retrieved Knowledge ===')==1 and 'Triple Paths:\n' not in final
        assert f"\n{block}\n\nYou are a factual question answering assistant." in final
        assert final.count(f"Original Question: {r['question']}\n") == 2
        tokens = count_tokens(r['requests'])
        assert tokens['online_tokens']==r['online']['total_tokens'] and tokens['judge_tokens']==r['judge']['total_tokens']
        keep = ('dataset','mode','kind','question_id','model','judge_model','stem','question','ground_truth',
                'generated_answer','correct','ircotstep','final_chunk_ids','final_triples')
        predictions.append({**{k:r[k] for k in keep},'n_sub':len(parts),'candidate_chunks':nc,'candidate_triples':nt,
                            'prompt_tokens':tokens['prompt_tokens'],'completion_tokens':tokens['completion_tokens'],
                            'total_tokens':tokens['online_tokens'],'judge_tokens':tokens['judge_tokens']})
    assert len(predictions)==len({r['question_id'] for r in predictions})==spec['n']
    assert len(ids_seen)==sum(prompts.values())
    proof = dict(dataset=DS,questions=len(predictions),calls=len(ids_seen),stage_counts=prompts,
                 sample_sha256=config['sample_sha256'],index_sha256=inputs['index_sha256'],
                 full20x20=sum(len(r['final_chunk_ids'])==len(r['final_triples'])==20 for r in predictions),
                 candidates_over20={k:sum(r['candidate_'+k]>20 for r in predictions) for k in ('chunks','triples')},
                 scope=scope_summary(scopes))
    out = STUDY/'report'
    out.mkdir(exist_ok=True)
    save(out/'proof.json',proof)
    path = out/f'{DS}_MoG_results.jsonl'
    data = ''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in predictions).encode()
    if path.exists():
        assert data==path.read_bytes()
    else:
        path.write_bytes(data)
    log('Verified',proof)


if __name__=='__main__':
    audit()
