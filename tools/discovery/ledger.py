"""Durable, per-attempt receipts. A saved successful slot is never sent again."""
import hashlib
import json
import os
from pathlib import Path
import tempfile
import time
import uuid

from .settings import ATTEMPTS, MODEL, URL, body_for
from tools.flash_run.meter import Meter, PRICES, STOP, add_usage as totals, now


def encoded(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def digest(value):
    return hashlib.sha256(encoded(value)).hexdigest()


def checkpoint(file, data):
    """Atomic replacement and fsync, including the directory containing the new name."""
    file = Path(file)
    file.parent.mkdir(exist_ok=True, parents=True)
    content = encoded(dict(data=data, sha256=digest(data))) + b'\n'
    with tempfile.NamedTemporaryFile(dir=file.parent, prefix='.partial-', delete=False) as f:
        f.write(content)
        f.flush()
        os.fsync(f.fileno())
    os.replace(f.name, file)
    fd = os.open(file.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def load(file):
    obj = json.loads(Path(file).read_bytes())
    if obj['sha256'] != digest(obj['data']):
        raise ValueError('Corrupt checkpoint: ' + Path(file).name)
    return obj['data']


def usage_of(raw):
    return {**{k: raw.get(k) for k in PRICES[:3]},
            'cached_tokens': (raw.get('prompt_tokens_details') or {}).get('cached_tokens'),
            'reasoning_tokens': (raw.get('completion_tokens_details') or {}).get('reasoning_tokens')}


def validate(r):
    if r['model'] != MODEL:
        return 'wrong_model'
    p, c, n, cache, reason = (r['usage'][k] for k in PRICES)
    if (not all(type(v) is int and v >= 0 for v in (p, c, n)) or not p or p+c != n
            or cache is not None and not 0 <= cache <= p
            or reason is not None and not 0 <= reason <= c):
        return 'missing_or_invalid_usage'
    if r['finish'] != 'stop' or not r['output'] or not r['id']:
        return 'unusable_response'
    if reason is not None and (reason > 0) != (r['stage'] == 'initial_answer'):
        return 'wrong_thinking_mode'
    if r['stage'] == 'judge' and r['output'] not in ('0', '1'):
        return 'invalid_verdict'
    return None


def identity(run_id, qid, stage, ordinal, body):
    return digest(dict(run_id=run_id, qid=qid, stage=stage, ordinal=ordinal, endpoint=URL, body=body))


def verify(r, run_id, qid):
    assert r['run_id'] == run_id and r['qid'] == qid and r['url'] == URL
    assert r['body'] == body_for(r['stage'], r['body']['messages'][0]['content'])
    assert r['key'] == identity(run_id, qid, r['stage'], r['ordinal'], r['body'])
    if r['status'] == 'ok':
        assert r['usage'] == usage_of(r['raw_usage']) and validate(r) is None


def summarize(r, path, root):
    return dict(stage=r['stage'], ordinal=r['ordinal'], key=r['key'], id=r['id'],
                ref=str(path.relative_to(root)), seconds=r['seconds'], attempt=r['attempt'], **r['usage'])


class DiscoveryMeter(Meter):
    def __init__(self, client, qid, root, run_id, session, *, retry_uncertain=False):
        super().__init__(client, qid)
        self.root, self.run_id, self.session = root, run_id, session
        self.retry_uncertain = retry_uncertain
        self.reused = []
        self.finished = None

    def _call(self, content, *, thinking=False):
        stage = self.stage(content)
        assert thinking == (stage == 'initial_answer')
        ordinal = 1 + sum(c['stage'] == stage for c in self.calls)
        body = body_for(stage, content)
        key = identity(self.run_id, self.qid, stage, ordinal, body)
        folder = self.root/'attempts'/self.qid
        slot = f'{stage}_{ordinal:03d}'
        files = sorted(folder.glob(slot + '_*.json'))
        records = [load(p) for p in files]
        for i, r in enumerate(records, 1):
            verify(r, self.run_id, self.qid)
            if r['key'] != key or r['attempt'] != i or (r['status'] == 'ok' and i != len(files)):
                raise ValueError('Checkpoint conflict, refusing to regenerate')
        if records and records[-1]['status'] == 'ok':
            record, path = records[-1], files[-1]
            self.reused.append(key)
        else:
            if records and records[-1]['status'] == 'pending' and not self.retry_uncertain:
                raise RuntimeError('Unresolved in-flight call. Review the receipt before retrying.')
            record, path = self.fetch_slot(folder, slot, stage, ordinal, body, key, len(files))
        self.calls.append(summarize(record, path, self.root))
        return record['output']

    def fetch_slot(self, folder, slot, stage, ordinal, body, key, previous):
        for attempt in range(previous + 1, ATTEMPTS + 1):
            if STOP.is_set() or self.client is None:
                raise RuntimeError('New API requests disabled')
            path = folder/f'{slot}_{attempt:02d}.json'
            assert not path.exists()
            r = dict(run_id=self.run_id, session=self.session, qid=self.qid, stage=stage,
                     ordinal=ordinal, attempt=attempt, key=key, body=body, url=URL, status='pending',
                     receipt=uuid.uuid4().hex, started=now())
            checkpoint(path, r)
            started = time.monotonic()
            retry, halt = False, False
            try:
                response = self.client.chat.completions.create(**body)
            except Exception as exc:
                elapsed = time.monotonic() - started
                code = getattr(exc, 'status_code', None)
                kind = type(exc).__name__
                quota = any(x in str(getattr(exc, 'code', '')).lower() for x in ('quota', 'insufficient'))
                retry = not quota and (code in (408, 409, 429) or (code and 500 <= code < 600)
                                       or kind in ('APITimeoutError', 'APIConnectionError'))
                halt = not retry
                r.update(status='error', error=kind, http_status=code, usage=None, quota=quota)
            else:
                elapsed = time.monotonic() - started
                choice = response.choices[0] if response.choices else None
                raw = response.usage.model_dump() if response.usage else {}
                text = (choice.message.content or '') if choice else ''
                r.update(model=response.model, id=response.id, finish=choice.finish_reason if choice else None,
                         raw_usage=raw, usage=usage_of(raw), visible=text, output=self.clean_llm_content(text),
                         http_status=200, fingerprint=getattr(response, 'system_fingerprint', None))
                reason = validate(r)
                r.update(status='rejected' if reason else 'ok', error=reason)
                retry = reason in ('invalid_verdict', 'unusable_response')
                halt = reason is not None and not retry
            self.finished = time.monotonic()
            delay = max(10 if r['http_status'] == 429 else 0, 2**attempt) if retry and attempt < ATTEMPTS else 0
            r.update(seconds=elapsed, ended=now(), backoff_s=delay)
            checkpoint(path, r)
            if r['status'] == 'ok':
                return r, path
            if halt or not delay:
                STOP.set()
                raise RuntimeError('Discovery request failed, see sanitized attempt ledger')
            if STOP.wait(delay):
                raise RuntimeError('Run paused')
        raise RuntimeError('Attempt budget already exhausted')
