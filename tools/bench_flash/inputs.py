"""Immutable local inputs. These helpers never download data."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

REPO = Path(__file__).resolve().parents[2]
STUDY = Path(os.environ['MOG_FLASH_RUN_ROOT']).resolve(strict=True)
INDEX = Path(os.environ['MOG_BENCH_INDEX']).resolve(strict=True)
ARCHIVE = Path(os.getenv('MOG_ARCHIVE', REPO.parent.parent/'MoG_WWW2027'))
OFFICIAL = ARCHIVE/'audit/graphrag_bench_support/sources/official/questions'
ENCODER = ARCHIVE/'inference_probe/work/all-MiniLM-L6-v2'
DS = 'graphrag-bench'
BASE = '2c317271581b709ede9f48e9b1b1074b46ca7529'
sys.path.insert(0, str(ARCHIVE/'offline_round1'))
from fetch import REV, checked, files, plan

PUBLISHED = plan(DS)
GRAPH, CHUNKS, SCHEMA, QA, CORPUS = PUBLISHED.values()
SIZES = {'triple': 729026, 'entity': 214533, 'chunk': 48398}


def sha(p):
    with Path(p).open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def code():
    args = ['git', '-C', str(REPO)]
    subprocess.run(args+['diff','--exit-code',BASE,'--','models','config','schemas','tools/flash_run','tools/flash_eval'],check=True)
    assert not subprocess.check_output(args+['status','--porcelain'])
    return subprocess.check_output(args+['rev-parse','HEAD'],text=True).strip()


def read(p):
    return json.loads(Path(p).read_bytes())


def save(p,x):
    data=(json.dumps(x,ensure_ascii=False,indent=2)+'\n').encode()
    if p.is_file():
        assert p.read_bytes()==data,p
    else:
        with p.open('xb') as f:
            f.write(data)


def validate():
    for rel,loc in PUBLISHED.items():
        assert checked(loc,files[rel]),loc
    for line in (ARCHIVE/'inference_probe/inputs.sha256').read_text().splitlines():
        checksum,rel=line.split('  ')
        if rel.startswith('work/all-MiniLM-L6-v2/'):
            assert sha(ARCHIVE/'inference_probe'/rel)==checksum
    return {k:sha(p) for k,p in PUBLISHED.items()}


def log(*args):
    from datetime import datetime, timezone
    print(datetime.now(timezone.utc).isoformat(timespec='seconds'),*args,flush=True)
