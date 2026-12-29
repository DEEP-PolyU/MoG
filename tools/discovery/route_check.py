"""Probe the exact question-answer settings before any dataset is sent."""
from pathlib import Path
import sys,os,json,time,httpx
from openai import OpenAI


def main():
    os.umask(0o077)
    model=sys.argv[2]
    assert model in ('deepseek-v4.1-flash-1214-official','deepseek-v4.1-flash-1214-3rd','deepseek-v4.1-flash-1017','deepseek-v4.1-flash-1017-3rd')
    p=Path(sys.argv[1])
    assert p.stat().st_mode&0o777==0o600
    with OpenAI(api_key=p.read_text().strip(),base_url='https://discovery-api.intern-ai.org.cn/v1',
                timeout=360,max_retries=0,http_client=httpx.Client(timeout=360,follow_redirects=False)) as c:
        for flag in ('disabled','enabled'):
            start=time.monotonic()
            row=dict(model=model,flag=flag,utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()))
            try:
                prompt='只回复大写字母OK。' if flag=='disabled' else 'Calculate 37 times 13 plus 5. Output only the integer.'
                answer=c.chat.completions.create(model=model,stream=False,temperature=.3,
                    messages=[{'role':'user','content':prompt}],extra_body={'thinking':{'type':flag}})
                m=answer.choices[0].message
                row.update(status=200,result_model=answer.model,correct=(m.content or '').strip()==('OK' if flag=='disabled' else '486'),
                           reasoning=bool(getattr(m,'reasoning_content',None)),finish=answer.choices[0].finish_reason,
                           usage=answer.usage.model_dump() if answer.usage else None)
            except Exception as e:
                msg=str(e.body.get('message','')) if isinstance(getattr(e,'body',None),dict) else ''
                row.update(status=getattr(e,'status_code',None),kind=type(e).__name__,cause=type(e.__cause__).__name__,
                           detail=msg[:180] if 'sk-' not in msg and 'Bearer' not in msg else 'redacted')
            row['seconds']=round(time.monotonic()-start,2)
            print(json.dumps(row,ensure_ascii=False),flush=True)
            if row['status']!=200:break


if __name__=='__main__':
    main()
