from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import subprocess
from tempfile import NamedTemporaryFile


def file_sha256(path):
    with open(path, "rb") as stream:
        return stream_sha256(stream)


def stream_sha256(stream):
    digest = hashlib.sha256()
    for block in iter(lambda: stream.read(1024 * 1024), b""):
        digest.update(block)
    return digest.hexdigest()


def json_sha256(value):
    encoded = json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def source_version(root):
    files = [root / "main.py", root / "requirements.txt"]
    for folder in ("models", "config"):
        files.extend((root / folder).rglob("*.py"))
    checksum = json_sha256({p.relative_to(root).as_posix(): file_sha256(p) for p in files})
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=root, stderr=subprocess.DEVNULL,
            text=True, timeout=5,
        ).strip()
    except (OSError, subprocess.SubprocessError):
        commit = None
    return {"git_commit": commit, "source_sha256": checksum}


@contextmanager
def atomic_writer(path, mode="w"):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    options = {} if "b" in mode else {"encoding": "utf-8", "newline": "\n"}
    with NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", mode=mode,
                            delete=False, **options) as stream:
        temp = Path(stream.name)
        try:
            yield stream
            stream.flush()
            os.fsync(stream.fileno())
            stream.close()
            os.replace(temp, path)
        finally:
            temp.unlink(missing_ok=True)
