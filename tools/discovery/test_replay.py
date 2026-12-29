"""Replay a completed seed-0 pilot against its own Discovery receipts. No API client."""
import gc
import unittest

from mog_telemetry import capture
from .freeze import STUDY, read
from .ledger import DiscoveryMeter, digest, load
from .preflight import checked_graph
from .protocol import completed, schedule
from tools.bench_flash.run import infer
from tools.flash_run.graph_loader import threadpool_limits


def strip_clock(trace):
    return {**trace, 'rerank_seconds':None,
            'steps':[{**s,'seconds':None} for s in trace['steps']]}


class StoredTrajectory(unittest.TestCase):
    def test_pilot(self):
        run = load(STUDY/'run.json')
        manifest = read(STUDY/'manifest.json')
        count = 0
        with threadpool_limits(limits=1):
            for ds, items in schedule().items():
                graph, schema = checked_graph(ds)
                meta = manifest['datasets'][ds]['graph']
                for item in items:
                    row, saved = completed(STUDY,item,run['run_id'],meta)
                    met = DiscoveryMeter(None,item['question_id'],STUDY,run['run_id'],'offline')
                    with capture() as trace:
                        replay = infer(graph,met,item['question'],dataset=ds,schema=schema)
                    self.assertTrue(all(replay[k]==row[k] for k in replay), item['question_id'])
                    self.assertEqual(digest(strip_clock(trace)),digest(strip_clock(row['telemetry'])),item['question_id'])
                    self.assertTrue(all(graph.chunk_id2text[c]==v for c,v in row['documents'].items()))
                    met.phase = 'judge'
                    value = met.eval(item['question'],item['ground_truth'],row['generated_answer'])
                    self.assertEqual(value, str(row['correct']))
                    self.assertEqual(met.calls,row['requests'])
                    self.assertEqual(len(met.reused),len(saved))
                    count += len(saved)
                print('Offline replay OK',ds,len(items), 'cumulative receipts',count,flush=True)
                del graph
                gc.collect()
        print('No new requests. Verified prompts, sub-answers, routing, rankings, evidence, answers and judges.')
