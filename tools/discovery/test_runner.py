"""No network. Integration test uses one historical answer and the local Hotpot graph."""
from pathlib import Path
from tempfile import TemporaryDirectory
import time
from types import SimpleNamespace as Obj
import unittest
from unittest.mock import MagicMock, patch

from .freeze import PRIOR, STUDY, filename, read
from .ledger import DiscoveryMeter, STOP, load, checkpoint
from .protocol import completed, schedule
from .runner import process, checked_graph
from .settings import MODEL, SEED, STAGES, body_for


def response(text='0', model=MODEL, usage=None):
    usage = usage or dict(prompt_tokens=9, completion_tokens=2, total_tokens=11)
    return Obj(id='fake', model=model, usage=Obj(model_dump=lambda:usage),
               choices=[Obj(message=Obj(content=text, reasoning_content='never store'), finish_reason='stop')])


class LedgerTests(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.addCleanup(self.tmp.cleanup)
        self.addCleanup(STOP.clear)
        self.client = MagicMock()
        self.send = self.client.chat.completions.create
        self.send.return_value = response()
        self.new = lambda:DiscoveryMeter(self.client, 'x', self.root, 'run', 'session')

    def test_protocol(self):
        self.assertEqual(SEED, 0)
        for stage in STAGES:
            request = body_for(stage, 'x')
            self.assertEqual((request['model'],request['seed'],request['stream']), (MODEL,0,False))
            self.assertEqual(request['extra_body']['thinking']['type']=='enabled',stage=='initial_answer')
        work = schedule()
        self.assertEqual([len(rows) for rows in work.values()], [10]*4)
        self.assertEqual(sum(x['kind']=='OE' for x in work['graphrag-bench']), 2)

    def test_resume_and_drift(self):
        met = self.new()
        met.phase = 'decompose'
        self.assertEqual(met.call_api('x'), '0')
        resumed = self.new()
        resumed.phase = 'decompose'
        self.assertEqual(resumed.call_api('x'), '0')
        self.assertEqual(met.calls,resumed.calls)
        self.assertEqual(len(resumed.reused),1)
        path = self.root/met.calls[0]['ref']
        self.assertNotIn('never store', path.read_text())
        self.assertIsNone(met.calls[0]['cached_tokens'])
        changed = self.new()
        changed.phase = 'decompose'
        with self.assertRaises(ValueError):
            changed.call_api('y')
        self.assertEqual(self.send.call_count,1)
        path.write_bytes(path.read_bytes().replace(b'"output":"0"', b'"output":"1"'))
        with self.assertRaises(ValueError):
            load(path)

    def test_unfinished(self):
        self.send.side_effect = KeyboardInterrupt
        met = self.new()
        met.phase = 'decompose'
        with self.assertRaises(KeyboardInterrupt):
            met.call_api('x')
        with self.assertRaises(RuntimeError):
            met.call_api('x')
        self.assertEqual(self.send.call_count,1)

    def test_invalid_model_and_stop(self):
        self.send.return_value = response(model='other')
        met = self.new()
        met.phase = 'sub_answer'
        with self.assertRaises(RuntimeError):
            met.call_api('x')
        self.assertTrue(STOP.is_set())
        self.assertEqual(self.send.call_count,1)

    def test_retry(self):
        err = RuntimeError('sensitive')
        err.status_code = 429
        self.send.side_effect = [err, response('invalid'), response('1')]
        met = self.new()
        met.phase='judge'
        with patch.object(STOP, 'wait', return_value=False):
            self.assertEqual(met.call_api('x'), '1')
        entries = [load(p) for p in sorted(self.root.glob('attempts/x/*.json'))]
        self.assertEqual([x['status'] for x in entries],['error','rejected','ok'])
        self.assertNotIn('sensitive', str(entries))
        self.assertEqual(met.calls[0]['attempt'],3)

    def test_resume_at_judge(self):
        ds = 'hotpot'
        index = read(PRIOR[ds]/'sample.json')['datasets'][ds]['sample'][0]
        item = read(filename(ds))[index]
        qid = item['question_id']
        row = read(PRIOR[ds]/'cases'/qid/'plain.json')
        entries = [read(PRIOR[ds]/r['ref']) for r in row['requests']]
        meta = read(STUDY/'manifest.json')['datasets'][ds]['graph']
        graph, schema = checked_graph(ds)
        def mock(**body):
            entry = entries.pop(0)
            self.assertEqual(body, body_for(entry['stage'],entry['prompt']))
            return response(entry['output'],usage=entry['raw_usage'])
        self.send.side_effect = mock
        args = [item,graph,schema,self.client,'tmp','first',meta,time.monotonic()]
        with patch.object(DiscoveryMeter, 'eval', side_effect=KeyboardInterrupt):
            with self.assertRaises(KeyboardInterrupt):
                process(*args, root=self.root)
        self.assertEqual(len(entries),1)
        args[1] = None
        args[5] = 'resume'
        process(*args, root=self.root)
        self.assertEqual(len(entries),0)
        process(*args, root=self.root)
        self.assertEqual(self.send.call_count, len(row['requests']))
        result, logs = completed(self.root, item, 'tmp', meta)
        self.assertEqual(result['correct'],row['correct'])
        self.assertTrue(result['restored_prediction'])
        self.assertEqual([r['stage'] for r in logs if r['session']=='resume'],['judge'])
