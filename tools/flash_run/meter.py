"""Per-question checkpoints. Keys include stage, exact prompt, model and generation options."""
import hashlib
import json
import os
from pathlib import Path
import time
import random
from datetime import datetime, timezone
import threading
from .freeze import HERE
from .graph_loader import LLMCompletionCall

MODEL="deepseek-v4.1-flash-1017"
OPTIONS={"model":MODEL,"temperature":0.3,"extra_body":{"thinking":{"type":"disabled"}}}
STOP=threading.Event()
FILE_LOCK=threading.Lock()
PRICES=("prompt_tokens","completion_tokens","total_tokens","cached_tokens","reasoning_tokens")


def now():
    return datetime.now(timezone.utc).isoformat()


def read(p):
    return json.loads(Path(p).read_bytes())


def save(p,data):
    p=Path(p)
    p.parent.mkdir(exist_ok=True,parents=True)
    temp=p.with_name(p.name+'.tmp')
    with temp.open('w',encoding='utf-8') as stream:
        json.dump(data,stream,ensure_ascii=False)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())
    temp.replace(p)


def log_event(name,data):
    with FILE_LOCK, (HERE/name).open('a',encoding='utf-8') as fp:
        fp.write(json.dumps(dict(time=now(),**data),ensure_ascii=False)+'\n')


def add_usage(records):
    return {k:sum(t[k] for t in records) if all(t[k] is not None for t in records) else None for k in PRICES}


class Meter(LLMCompletionCall):
    def __init__(self,client,qid):
        self.client=client
        self.qid=qid
        self.calls=[]
        self.phase=None
        self.error=None

    def stage(self,prompt):
        if self.phase=='final':
            if prompt.startswith("You are a factual question answering assistant."):
                return "initial_answer"
            if "using iterative retrieval with chain-of-thought reasoning" in prompt[:220]:
                return "ircot_reason"
            if "based on the provided knowledge context." in prompt[:220]:
                return "ircot_answer"
            raise ValueError("unrecognized generation stage")
        assert self.phase in ("decompose","sub_answer","judge")
        return self.phase

    def call_api(self,content,*,thinking=False):
        try:
            return self._call(content,thinking=thinking)
        except Exception as exc:
            self.error=exc
            raise

    def _call(self,content,*,thinking=False):
        stage=self.stage(content)
        ordinal=1+sum(c['stage']==stage for c in self.calls)
        message={"role":"user","content":content}
        body={**OPTIONS,"messages":[message]}
        if thinking:
            assert stage=="initial_answer"
            body["extra_body"]={"thinking":{"type":"enabled"}}
        key=hashlib.sha256(json.dumps(body,sort_keys=True,ensure_ascii=False).encode()).hexdigest()
        name=f"{stage}_{ordinal}_{key}"
        path=HERE/'calls'/self.qid/(name+'.json')
        if path.exists():
            record=read(path)
            assert record['prompt']==content and record['usage']['total_tokens']>0
        else:
            record=self.fetch(body,stage,ordinal,key,path)
        assert record['model']==MODEL and record['stage']==stage and record['key']==key
        self.calls.append({"stage":stage,"ordinal":ordinal,"key":key,"ref":str(path.relative_to(HERE)),
                           **record["usage"]})
        return record['output']

    def fetch(self,body,stage,ordinal,key,path):
        for retry in range(6):
            if STOP.is_set():
                raise RuntimeError("run paused")
            start=time.monotonic()
            try:
                completion=self.client.chat.completions.create(**body)
            except Exception as exc:
                status=getattr(exc,"status_code",None)
                code=str(getattr(exc,"code",""))[:42]
                log_event("errors.jsonl",dict(qid=self.qid,stage=stage,kind=type(exc).__name__,
                       status=status,code=code,attempt=retry+1,key=key))
                if status in (401,402,403,404) or 'quota' in code.lower() or 'insufficient' in code.lower():
                    STOP.set()
                    raise RuntimeError(f"provider unavailable {status}") from None
                if retry==5 or (status and status<500 and status not in (408,409,429)):
                    raise RuntimeError(f"request failed {type(exc).__name__} {status}") from None
                delay=min(60,2**(retry+1)) + random.random()
                if status==429:
                    delay=max(delay,10)
                STOP.wait(delay)
                continue
            u=completion.usage.model_dump() if completion.usage else {}
            choice=completion.choices[0]
            clean=self.clean_llm_content(choice.message.content or "")
            usage={k:u.get(k) for k in PRICES[:3]}
            usage["cached_tokens"]=(u.get("prompt_tokens_details") or {}).get("cached_tokens") or 0
            usage["reasoning_tokens"]=(u.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0
            record=dict(qid=self.qid,stage=stage,ordinal=ordinal,key=key,model=completion.model,
                        id=completion.id,time=now(),wall_seconds=round(time.monotonic()-start,4),
                        finish=choice.finish_reason,usage=usage,raw_usage=u,api_attempt=retry+1,
                        prompt=body["messages"][0]["content"],output=clean)
            if (completion.model!=MODEL or not u or not clean or choice.finish_reason!='stop'
                    or (stage=='judge' and clean not in ('0','1')) or
                    usage["total_tokens"]!=usage["prompt_tokens"]+usage["completion_tokens"]):
                reject=HERE/'rejected'/self.qid/(path.stem+f"_{time.time_ns()}.json")
                save(reject,record)
                log_event("errors.jsonl",dict(qid=self.qid,stage=stage,key=key,kind='unusable_response',
                          finish=choice.finish_reason,model=completion.model))
                if not u or completion.model!=MODEL:
                    STOP.set()
                if retry>=2 or STOP.is_set():
                    raise RuntimeError('invalid API response')
                continue
            save(path,record)
            return record
