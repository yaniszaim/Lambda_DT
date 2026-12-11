"""Self-contained runtime for the V32 simulator half (runs on the Mac; no market data).

The campaign signature covers only the files in this folder plus its config, so work on the
historical (CBS) half of V32 never invalidates a running simulator campaign, and vice versa."""
import contextlib
import fcntl
import hashlib
import json
import os
from pathlib import Path
import socket
import time

SIM_ROOT = Path(__file__).resolve().parent


class Busy(RuntimeError):
    pass


def read(path):
    return json.loads(Path(path).read_text())


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, default=str).encode()).hexdigest()


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(f'.{os.getpid()}.tmp')
    temp.write_text(json.dumps(value, indent=2, default=_default, allow_nan=True))
    temp.replace(path)


def _default(x):
    try:
        import numpy as np
        if isinstance(x, np.generic):
            return x.item()
        if isinstance(x, np.ndarray):
            return x.tolist()
    except ImportError:
        pass
    return str(x)


@contextlib.contextmanager
def lock(path, wait=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a+') as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | (0 if wait else fcntl.LOCK_NB))
        except BlockingIOError as error:
            raise Busy(str(path)) from error
        try:
            stream.seek(0)
            stream.truncate()
            stream.write(f'{socket.gethostname()} pid={os.getpid()} {time.strftime("%Y-%m-%dT%H:%M:%S")}\n')
            stream.flush()
            yield
        finally:
            fcntl.flock(stream, fcntl.LOCK_UN)


def campaign(config):
    root = SIM_ROOT/'results'/config['campaign']
    # Analysis-only files (report_*.py) and tests are excluded: revising the report never invalidates runs.
    source = {p.name: sha(p) for p in sorted(SIM_ROOT.glob('*.py')) if not p.name.startswith(('test_', 'report_'))}
    info = dict(config=config, source=source)
    signature = digest(info)
    with lock(root/'protocol.lock', wait=True):
        path = root/'protocol.json'
        if path.exists() and read(path)['signature'] != signature:
            raise RuntimeError('Simulator code or config changed since this campaign started; use a new campaign name.')
        if not path.exists():
            atomic_json(path, dict(signature=signature, **info))
    return root, signature


def done(root, task_id, signature):
    path = Path(root)/'tasks'/task_id/'complete.json'
    return path.exists() and read(path).get('signature') == signature


def mark_done(root, task_id, signature, **extra):
    atomic_json(Path(root)/'tasks'/task_id/'complete.json', dict(signature=signature, **extra))
