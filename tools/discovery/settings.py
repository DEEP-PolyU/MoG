"""The only online route for the Discovery ordinary MoG experiment."""
import os
from pathlib import Path
import stat

MODEL = 'deepseek-v4.1-flash-1017'
URL = 'https://discovery-api.intern-ai.org.cn/v1'
TEMPERATURE = 0.3
TIMEOUT = 120
STAGES = ('decompose', 'sub_answer', 'initial_answer', 'judge')
SEED = 0
WORKERS = 2
ATTEMPTS = 4


def body_for(stage, prompt):
    assert stage in STAGES and prompt.strip()
    flag = 'enabled' if stage == 'initial_answer' else 'disabled'
    return dict(model=MODEL, temperature=TEMPERATURE, stream=False, seed=SEED,
                messages=[dict(role='user', content=prompt)], extra_body={'thinking': {'type': flag}})


def connect():
    import httpx
    from openai import OpenAI
    key_path = Path(os.environ['MOG_DISCOVERY_KEY_FILE'])
    with os.fdopen(os.open(key_path, os.O_RDONLY | os.O_NOFOLLOW)) as f:
        attr = os.fstat(f.fileno())
        if not stat.S_ISREG(attr.st_mode) or attr.st_uid != os.geteuid() or stat.S_IMODE(attr.st_mode) != 0o600:
            raise PermissionError('Use a private owner-only 0600 credential file')
        token = f.read().strip()
    if not token or not token.isascii() or any(c.isspace() for c in token):
        raise ValueError('Invalid credential format')
    return OpenAI(base_url=URL, api_key=token, timeout=TIMEOUT, max_retries=0,
                  http_client=httpx.Client(timeout=TIMEOUT, follow_redirects=False))
