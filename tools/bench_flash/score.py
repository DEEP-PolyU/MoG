"""Score the portable result file using only the standard library and the frozen MoG metrics."""
import argparse
from collections import Counter
import csv
import io
import json
import math
from pathlib import Path
from statistics import mean, median
from tools.flash_eval.metrics import answer_metrics, normalize

CLOSED = ('MC','MS','TF')
METRICS = ('acc','match','em','f1')


def exact_label(r):
    if r['kind'] not in CLOSED:
        return None
    return int(r['generated_answer'].strip().casefold()==r['ground_truth'].strip().casefold())


def status(value, target, tolerance):
    delta = value-target
    return 'met' if delta >= -1e-10 else ('within_tolerance' if delta >= -tolerance-1e-10 else 'below')


def wilson(correct,n):
    z = 1.959963984540054
    p = correct/n
    a, b = p+z*z/(2*n), z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))
    return [100*x/(1+z*z/n) for x in (a-b,a+b)]


def row_score(r):
    metrics = answer_metrics(r)
    label = exact_label(r)
    gold, pred = r['ground_truth'],r['generated_answer']
    return dict(question_id=r['question_id'],kind=r['kind'],**metrics,
                exact_label=label,match_label_check=metrics['match'] if label is None else label,
                empty_normalized_gold=int(not normalize(gold)),gold_words=len(gold.split()),
                predicted_words=len(pred.split()),n_sub=r['n_sub'],candidate_chunks=r['candidate_chunks'],
                candidate_triples=r['candidate_triples'],chunks=len(r['final_chunk_ids']),
                triples=len(r['final_triples']),online_tokens=r['total_tokens'],judge_tokens=r['judge_tokens'],
                stem=r['stem'],ground_truth=gold,generated_answer=pred)


def aggregate(group, rows):
    labels = [r['exact_label'] for r in rows if r['exact_label'] is not None]
    return dict(group=group,n=len(rows),correct=sum(r['acc'] for r in rows),
                **{k+'_pct':100*mean(r[k] for r in rows) for k in METRICS},
                matched=sum(r['match'] for r in rows),exact=sum(r['em'] for r in rows),
                label_n=len(labels),label_correct=sum(labels) if labels else None,
                label_checked_match_pct=100*mean(r['match_label_check'] for r in rows),
                median_gold_words=median(r['gold_words'] for r in rows),
                median_predicted_words=median(r['predicted_words'] for r in rows),
                mean_steps=mean(r['n_sub'] for r in rows),mean_online_tokens=mean(r['online_tokens'] for r in rows),
                mean_judge_tokens=mean(r['judge_tokens'] for r in rows))


def write(path, data):
    if path.exists():
        assert data == path.read_bytes(), path
    else:
        with path.open('xb') as stream:
            stream.write(data)


def spreadsheet(path,rows):
    buf = io.StringIO(newline='')
    writer = csv.DictWriter(buf,fieldnames=list(rows[0]))
    writer.writeheader()
    for row in rows:
        # Prevent a text value from being evaluated as a spreadsheet formula.
        writer.writerow({key:("'"+v if isinstance(v,str) and v.lstrip().startswith(('=','+','-','@')) else v)
                         for key,v in row.items()})
    write(path,buf.getvalue().encode('utf-8-sig'))


def analyze(root):
    spec = json.loads((root/'sample.json').read_bytes())
    proof = json.loads((root/'report/proof.json').read_bytes())
    results = root/'report/graphrag-bench_MoG_results.jsonl'
    with results.open(encoding='utf-8') as stream:
        raw = [json.loads(line) for line in stream]
    assert len(raw)==len({x['question_id'] for x in raw})==spec['n']==proof['questions']==50
    assert Counter(r['kind'] for r in raw)==spec['counts']
    for item,result in zip(spec['items'],raw,strict=True):
        assert all(item[k]==result[k] for k in ('question_id','stem','question','kind','ground_truth'))
        assert result['model']==result['judge_model']=='deepseek-v4.1-flash-1017'
        assert result['mode']=='plain' and not result['ircotstep']
    rows = list(map(row_score,raw))
    by_type = [aggregate(k,[r for r in rows if r['kind']==k]) for k in ('TF','MC','MS','FB','OE')]
    overall = aggregate('all',rows)
    assert sum(x['n'] for x in by_type)==len(rows)
    oe = by_type[-1]
    targets = []
    for k in METRICS:
        value = overall[k+'_pct']
        goal = spec['targets_pct'][k]
        tol = spec['tolerance_pp']
        targets.append(dict(metric=k,target_pct=goal,actual_pct=value,delta_pp=value-goal,
                            tolerance_pp=tol,status=status(value,goal,tol)))
    empty = [r for r in rows if r['empty_normalized_gold']]
    def ids(pred):
        return [r['question_id'] for r in rows if pred(r)]
    diagnostics = dict(
        acc_wilson_95_pct=wilson(overall['correct'],len(rows)),
        correct_without_match=ids(lambda r:r['acc'] and not r['match']),
        matched_but_incorrect=ids(lambda r:not r['acc'] and r['match']),
        incorrect=ids(lambda r:not r['acc']),
        normalized_empty_ref_n=len(empty),normalized_empty_ref_label_hits=sum(r['exact_label'] or 0 for r in empty),
        match_label_differences=ids(lambda r:r['match']!=r['match_label_check']),
        judge_label_differences=ids(lambda r:r['exact_label'] is not None and r['exact_label']!=r['acc']),
        oe_correct_without_match=ids(lambda r:r['kind']=='OE' and r['acc'] and not r['match']),
        oe_too_short_to_contain_ref=[r['question_id'] for r in raw if r['kind']=='OE' and
                                     len(normalize(r['generated_answer']))<len(normalize(r['ground_truth']))],
        match_pct_if_perfect_outside_oe=100*(len(rows)-oe['n']+oe['matched'])/len(rows),
        online_tokens=sum(r['online_tokens'] for r in rows),judge_tokens=sum(r['judge_tokens'] for r in rows))
    summary = dict(overall=overall,types=by_type,targets=targets,diagnostics=diagnostics)
    out = root/'scored'
    out.mkdir(exist_ok=True)
    spreadsheet(out/'per_question.csv',rows)
    spreadsheet(out/'qa.csv',[overall,*by_type])
    spreadsheet(out/'targets.csv',targets)
    spreadsheet(out/'budgets.csv',[proof['scope']])
    write(out/'summary.json',(json.dumps(summary,indent=2,ensure_ascii=False)+'\n').encode())
    print(json.dumps(overall,ensure_ascii=False))


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('root',type=Path,help='Result directory with sample.json and report/')
    analyze(parser.parse_args().root.resolve(strict=True))
