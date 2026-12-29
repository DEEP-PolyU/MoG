"""GraphRAG-Bench drops free-form questions from Match only. Retain every underlying metric."""
from statistics import mean

from tools.flash_eval.metrics import answer_metrics

BENCH = 'graphrag-bench'
VALID_KINDS = frozenset(['MC','MS','TF','FB','OE'])


def scored(row):
    bench = row['dataset'] == BENCH
    if bench and row['kind'] not in VALID_KINDS:
        raise ValueError('Unknown GraphRAG-Bench type')
    metrics = answer_metrics(row)
    included = not bench or row['kind'] != 'OE'
    checked = metrics['match']
    if bench and row['kind'] in ('MC','MS','TF'):
        checked = int(row['generated_answer'].strip().casefold() == row['ground_truth'].strip().casefold())
    return dict(question_id=row['question_id'],dataset=row['dataset'],kind=row.get('kind','QA'),
                acc=metrics['acc'],em=metrics['em'],f1=metrics['f1'],match_included=int(included),
                match=metrics['match'] if included else None,match_all=metrics['match'],
                label_check_match=checked if included else None)


def summarize(scores):
    n = len(scores)
    if not n or len({r['question_id'] for r in scores}) != n:
        raise ValueError('Empty or duplicated evaluation')
    m = [r for r in scores if r['match_included']]
    pct = lambda rows,k: round(100*mean(r[k] for r in rows),8) if rows else None
    return dict(questions=n,correct=sum(r['acc'] for r in scores),acc_pct=pct(scores,'acc'),
                match_n=len(m),matched=sum(r['match'] for r in m),match_pct=pct(m,'match'),
                em_pct=pct(scores,'em'),f1_pct=pct(scores,'f1'),match_all_pct=pct(scores,'match_all'),
                label_checked_match_pct=pct(m,'label_check_match'))


def breakdown(rows):
    scores = list(map(scored,rows))
    return {'overall':summarize(scores),'by_type':{k:summarize([r for r in scores if r['kind']==k])
            for k in sorted(set(s['kind'] for s in scores))}}
