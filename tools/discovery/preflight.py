"""Reload all four graphs and replay the historical 1017 samples without any new requests."""
import gc

from mog_telemetry import capture
import hashlib
import json
import os

from .freeze import DATASETS, DS, PRIOR, STUDY, filename, log, read, save, sha
from tools.bench_flash.inputs import SCHEMA, plan
from tools.bench_flash.index import load_graph as load_bench
from tools.bench_flash.run import infer
from tools.flash_run.graph_loader import load_graph, threadpool_limits
from tools.flash_run.meter import Meter, OPTIONS


def checked_graph(ds):
    data = read(STUDY/'manifest.json')['datasets'][ds]
    if ds==DS:
        graph,meta = load_bench()
        schema = SCHEMA
    else:
        graph,schema,meta = load_graph(ds)
        graph.config.retrieval.flash_final_reasoning = True
        graph.data_loader.raw_data = None
    assert meta == data['graph'] and sha(schema)==data['graph']['schema_sha256']
    assert sha(filename(ds))==data['input_sha256']
    assert graph.config.retrieval.flash_final_reasoning
    return graph,schema


class Past(Meter):
    """Read from a separate, older run only for the offline preflight, never write response files."""
    def __init__(self,ds,prior):
        super().__init__(None,prior['question_id'])
        self.ds=ds
        self.prior=prior

    def _call(self,content,*,thinking=False):
        rec=self.prior['requests'][len(self.calls)]
        assert rec['stage']==self.stage(content)
        x=read(PRIOR[self.ds]/rec['ref'])
        options={**OPTIONS,'messages':[{'role':'user','content':content}]}
        if thinking:
            options['extra_body']={'thinking':{'type':'enabled'}}
        assert x['model']==OPTIONS['model'] and x['finish']=='stop'
        assert hashlib.sha256(json.dumps(options,sort_keys=True,ensure_ascii=False).encode()).hexdigest()==x['key']==rec['key']
        assert x['prompt']==content and x['qid']==self.qid
        self.calls.append(rec)
        return x['output']


def preflight(ds):
    graph,schema=checked_graph(ds)
    items=read(filename(ds))
    prior=read(PRIOR[ds]/'sample.json')
    order=prior['sample'] if ds==DS else prior['datasets'][ds]['sample']
    assert len(order)==50
    total=steps=0
    for j,i in enumerate(order,1):
        item=items[i]
        old=read(PRIOR[ds]/'cases'/item['question_id']/'plain.json')
        assert old['question']==item['question'] and old['ground_truth']==item['ground_truth']
        met=Past(ds,old)
        with capture() as trace:
            row=infer(graph,met,item['question'],dataset=ds,schema=schema)
        assert len(trace['steps'])==len(row['sub_questions'])
        assert [x['id'] for x in trace['passages'] if x['final_rank']]==row['final_chunk_ids']
        assert [x['text'] for x in trace['facts'][:20]]==row['final_triples']
        json.dumps(trace,allow_nan=False)
        for k in row:
            assert row[k]==old[k],(ds,i,k)
        met.phase='judge'
        assert met.eval(item['question'],old['ground_truth'],row['generated_answer'])==str(old['correct'])
        assert met.calls==old['requests']
        total+=len(met.calls)
        steps+=len(row['sub_questions'])
        if j%10==0:
            log(ds,'verified historical replay',j,'/ 50')
    save(STUDY/f'preflight_{ds}.json',dict(dataset=ds,historical_model=OPTIONS['model'],questions=len(order),
        historical_requests=total,sub_queries=steps,api_calls=0,match_all_prompts_and_evidence=True))


if __name__=='__main__':
    os.umask(0o077)
    assert __debug__ and os.environ['PYTHONHASHSEED']=='2990'
    with threadpool_limits(limits=1):
        for name in DATASETS:
            if not (STUDY/f'preflight_{name}.json').exists():
                preflight(name)
                gc.collect()
