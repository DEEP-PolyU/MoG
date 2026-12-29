"""Bounded API compatibility tests on fabricated records. This module never reads benchmark rows."""
from argparse import ArgumentParser
import hashlib
import json
import os
from pathlib import Path
import time

import httpx
import json_repair
from openai import OpenAI

from models.retriever.modules.graph_agentic_decomposer import GraphAgenticDecomposer
from models.retriever.mixture_of_graph_question_answer_pipeline import (
    CHAIN_FINAL_HEAD, CHAIN_REASONING_HEAD, CHAIN_REASONING_INSTRUCTION,
    FLASH_FINAL_INSTRUCTION, MixtureOfGraphQuestionAnswerPipeline)
from models.utils import LLMCompletionCall

ROUTES = ('deepseek-v4.1-flash-1214-official','deepseek-v4.1-flash-1214-3rd',
          'deepseek-v4.1-flash-1017','deepseek-v4.1-flash-1017-3rd')
ENDPOINT = 'https://discovery-api.intern-ai.org.cn/v1'
QUESTION = 'In which city is the archive holding the original survey log for Expedition Alder-47 located?'
SUB = 'Which archive holds the original survey log for Expedition Alder-47?'
SCHEMA = '{"Nodes":["expedition","archive","city"],"Relations":["log held at","located in"]}'


def context():
    records = [('Cedar-31','Mica','Wrenfield'),('Laurel-35','Iris','Rainwater'),
               ('Hazel-24','Owl','Bellcreek'),('Juniper-71','Amber','Pineforest'),
               ('Elm-15','Stone','Larchpoint'),('Alder-41','Jade','Goldwell'),
               ('Alder-47','Aster','Larkhaven'),('Rowan-40','Birch','Bayside'),
               ('Maple-28','Flint','Greymill'),('Ash-52','Rose','Silverbrook')]
    chunks,triples=[],[]
    for i,(exp,archive,city) in enumerate(records):
        chunks.append(f'Accession register {905+i}. The original survey log for Expedition {exp} is held by the {archive} Archive. The collection includes field notes, survey tables, and annotated maps. The archive also maintains the original log in its bound format. Reproductions of photographs and maps can be requested separately. All dates in this collection follow the local civil calendar and accession numbers refer to the physical records.')
        triples.append((f'Expedition {exp}','original log held at',f'{archive} Archive'))
    for i,(exp,archive,city) in enumerate(reversed(records)):
        chunks.append(f'Municipal directory, entry {162+i}. The {archive} Archive is located in the city of {city}. Its main building houses the reference library as well as a reading room. Archival material is consulted by appointment. The reference desk is open on weekdays. Contact the local librarian before visiting for a special collection. Directions and building maps can be obtained at the entrance of the reading room.')
        triples.append((f'{archive} Archive','located in',city))
    assert len(set(chunks))==len(set(triples))==20
    pipe=MixtureOfGraphQuestionAnswerPipeline.__new__(MixtureOfGraphQuestionAnswerPipeline)
    return pipe.combine_retrieved_chunks_and_triples(chunks,triples,())


def run(client,model):
    def call(stage,prompt,expected,thinking=False):
        body=dict(model=model,temperature=.3,stream=False,messages=[dict(role='user',content=prompt)],
                  extra_body={'thinking':{'type':'enabled' if thinking else 'disabled'}})
        digest=hashlib.sha256(json.dumps(body,sort_keys=True,ensure_ascii=False).encode()).hexdigest()
        item=dict(model=model,stage=stage,request_sha256=digest,thinking_enabled=thinking)
        start=time.monotonic()
        try:
            r=client.chat.completions.create(**body)
            choice=r.choices[0]
            msg=choice.message
            out=LLMCompletionCall.clean_llm_content(None,msg.content or '')
            usage=r.usage.model_dump() if r.usage else {}
            reasoning_tokens=(usage.get('completion_tokens_details') or {}).get('reasoning_tokens') or 0
            outputs=expected(out)
            tokens_ok=bool(usage and usage['total_tokens']==usage['prompt_tokens']+usage['completion_tokens'])
            passed=(r.model==model and tokens_ok and choice.finish_reason=='stop' and outputs and (reasoning_tokens>0)==thinking)
            item.update(status=200,returned_model=r.model,finish=choice.finish_reason,output_ok=outputs,
                        reasoning_field=bool(getattr(msg,'reasoning_content',None)),reasoning_tokens=reasoning_tokens,
                        usage_valid=tokens_ok,prompt_tokens=usage.get('prompt_tokens'),completion_tokens=usage.get('completion_tokens'),
                        passed=passed)
        except Exception as exc:
            item.update(status=getattr(exc,'status_code',None),error=type(exc).__name__,passed=False)
        item.update(seconds=round(time.monotonic()-start,3))
        print(json.dumps(item),flush=True)
        return item

    def split_ok(text):
        items=json_repair.loads(text)
        if isinstance(items,dict):items=items.get('sub_questions',[])
        return isinstance(items,list) and len(items)>0 and all(
            isinstance(x,str) and bool(x.strip()) or isinstance(x,dict) and bool(x.get('sub-question')) for x in items)
    dec=GraphAgenticDecomposer.__new__(GraphAgenticDecomposer)
    prompt=dec.prompt_format(SCHEMA,QUESTION)
    first=call('decompose',prompt,split_ok)
    if first['status']!=200:return
    block=context()
    prompt=f'{CHAIN_REASONING_HEAD}\nContext: {block}\nSub-question: {SUB}\n{CHAIN_REASONING_INSTRUCTION}'
    call('sub_answer',prompt,lambda x: 'Aster Archive' in x)
    # Keep the synthetic preceding answer constant for a fair test of the final prompt on each route.
    subq=f'Initial analysis:\nSub-question 1: {SUB}\nSub-answer: Aster Archive'
    prompt=(f'{CHAIN_FINAL_HEAD}\n\nOriginal Question: {QUESTION}\n{subq}\n{block}\n\n'
            f'{CHAIN_REASONING_HEAD}\n\nOriginal Question: {QUESTION}\n{FLASH_FINAL_INSTRUCTION}\n')
    call('initial_answer',prompt,lambda x:x.strip(' .')=='Larkhaven',thinking=True)
    for pred,label in [('Larkhaven','1'),('Goldwell','0')]:
        judge=LLMCompletionCall.__new__(LLMCompletionCall)
        judge.call_api=lambda prompt:call(f'judge_{label}',prompt,lambda x:x==label)
        judge.eval(QUESTION,'Larkhaven',pred)


if __name__=='__main__':
    parser=ArgumentParser()
    parser.add_argument('models',choices=ROUTES,nargs='+')
    parser.add_argument('--key-file',type=Path)
    args=parser.parse_args()
    assert len(args.models)==len(set(args.models))
    os.umask(0o077)
    if args.key_file:
        assert args.key_file.stat().st_mode & 0o777==0o600
        key=args.key_file.read_text().strip()
    else:
        key=os.environ['TOKENPLAN_API_KEY']
    with OpenAI(api_key=key,base_url=ENDPOINT,timeout=90,max_retries=0,
                http_client=httpx.Client(timeout=90,follow_redirects=False)) as client:
        for model in args.models:
            run(client,model)
