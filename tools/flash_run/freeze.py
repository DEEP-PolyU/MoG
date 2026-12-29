"""Freeze a new question sample against the published dataset revision."""
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess
import sys

REPO = Path(__file__).resolve().parents[2]
ROOT = REPO.parent
ARCHIVE = ROOT.parent / "MoG_WWW2027"
HERE = Path(os.environ["MOG_FLASH_RUN_ROOT"]).resolve(strict=True)
sys.path.insert(0, str(ARCHIVE / "offline_round1"))
from fetch import REV, checked, files, plan

DATASETS = ("hotpot", "2wiki", "musique")
MODES = {"plain": "", "ircot5": "_IRCOT-5", "standard": "_standard", "evidence_only": "_evidence_only"}
ALGORITHM_GIT = "3c82071b3e476af3c5cd1ac32f9967c934f95373"
PREVIOUS_SAMPLE = ROOT / "validation/e2e_final_v2_flash_50/sample.json"
SEED = 2991
SAMPLE_SIZE = 50


def digest(blob):
    return hashlib.sha256(blob).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def write_once(path, document):
    blob = (json.dumps(document, indent=2, ensure_ascii=False) + "\n").encode()
    if path.exists():
        require(path.read_bytes() == blob, f"{path.name} already frozen with different content")
    else:
        with path.open("xb") as stream:
            stream.write(blob)


def check_repo():
    git = ["git", "-C", str(REPO)]
    subprocess.run(git + ["diff", "--exit-code", ALGORITHM_GIT, "--", "models", "config", "schemas"], check=True)
    status = subprocess.check_output(git + ["status", "--porcelain", "--", "models", "config", "schemas",
                                             "tools/flash_run", "tools/flash_eval"], text=True)
    require(not status, "Commit the runner before executing a study")
    return subprocess.check_output(git + ["rev-parse", "HEAD"], text=True).strip()


def freeze():
    previous_bytes = PREVIOUS_SAMPLE.read_bytes()
    previous = json.loads(previous_bytes)
    rng = random.Random(SEED)
    frozen = dict(seed=SEED, n=SAMPLE_SIZE, hf_revision=REV, new_git=ALGORITHM_GIT,
                  runner_git=check_repo(), previous_sample_sha256=digest(previous_bytes), datasets={})
    sources, annotations = {}, {}
    for dataset in DATASETS:
        release_path, local_path = list(plan(dataset).items())[3]
        require(checked(local_path, files[release_path]), f"Wrong QA file for {dataset}")
        blob = local_path.read_bytes()
        qa = json.loads(blob)
        require(len(qa) == 1000, f"Unexpected question count for {dataset}")
        excluded = set(previous["datasets"][dataset]["sample"])
        eligible = [i for i in range(len(qa)) if i not in excluded]
        ids = rng.sample(eligible, SAMPLE_SIZE)
        frozen["datasets"][dataset] = dict(qa=str(local_path), qa_sha256=digest(blob), sample=ids,
                                          population=len(qa), excluded=len(excluded))
        gold_path = ARCHIVE / "offline_round1/traces" / f"{dataset}_support.json"
        gold_blob = gold_path.read_bytes()
        gold = {r["qid"]: r["gold"] for r in json.loads(gold_blob)}
        require(len(gold) == len(qa), f"Missing support groups for {dataset}")
        sources[dataset] = {f"{dataset}_{i}": {"q": qa[i]["question"], "ref": qa[i]["answer"]} for i in ids}
        annotations[dataset] = dict(sha256=digest(gold_blob), support={f"{dataset}_{i}": gold[f"{dataset}_{i}"] for i in ids})
    (HERE / "report").mkdir(exist_ok=True, mode=0o700)
    write_once(HERE / "sample.json", frozen)
    write_once(HERE / "question_refs.json", sources)
    write_once(HERE / "report/support_ids.json", annotations)
    print(f"Frozen {SAMPLE_SIZE} paired questions per dataset, seed {SEED}.")


if __name__ == "__main__":
    os.umask(0o077)
    freeze()
