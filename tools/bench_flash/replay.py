"""Offline replay. Fail on any new prompt, retrieval divergence or call for an API response."""
import os
from .inputs import STUDY, code, log, read, save, sha
from .run import Meter, infer, load_graph, record_path, threadpool_limits


class FrozenCalls(Meter):
    def fetch(self, body, stage, ordinal, key, path):
        raise AssertionError((self.qid, stage, ordinal, 'no exact response in the frozen run'))


def main():
    os.umask(0o077)
    assert os.environ['PYTHONHASHSEED']=='2990' and __debug__
    code()
    sample = read(STUDY/'sample.json')
    assert sha(STUDY/'sample.json')==read(STUDY/'run.json')['sample_sha256']
    checked = steps = calls = 0
    with threadpool_limits(limits=1):
        graph, meta = load_graph()
        assert meta==read(STUDY/'graph_inputs.json')
        for item in sample['items']:
            qid = item['question_id']
            stored = read(record_path(qid))
            met = FrozenCalls(None,qid)
            row = infer(graph, met, item['question'])
            for field, value in row.items():
                assert value==stored[field], (qid,field)
            met.phase = 'judge'
            verdict = met.eval(item['question'],item['ground_truth'],row['generated_answer'])
            assert verdict==str(stored['correct']) and met.calls==stored['requests']
            checked += 1
            steps += len(row['sub_retrieval'])
            calls += len(met.calls)
            if checked%10==0:
                log('Exact replay',checked,'/',sample['n'])
    assert checked==sample['n']
    proof = dict(questions=checked,steps=steps,requests_matched=calls,new_requests=0,
                 check='Reload KG and vectors, replay exact saved responses, check all steps, budgets, evidence order, prompts and verdicts.')
    save(STUDY/'report'/'replay.json',proof)
    log('Replayed',proof)


if __name__=='__main__':
    main()
