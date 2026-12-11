"""Small stdlib-only safety layer. GPU checks run before importing torch."""
import contextlib
import fcntl
import hashlib
import json
import os
from pathlib import Path
import platform
import socket
import subprocess
import time
from datetime import date

ROOT = Path(__file__).resolve().parent


class PauseRun(Exception):
    """An orderly, resumable exit, not a completed experiment."""


def read(path):
    return json.loads(Path(path).read_text())


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, default=str).encode()).hexdigest()


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(2**20), b''):
            h.update(block)
    return h.hexdigest()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(f'.{os.getpid()}.tmp')
    with temp.open('w') as stream:
        json.dump(value, stream, indent=2, default=str, allow_nan=False)
        stream.flush()
        os.fsync(stream.fileno())
    temp.replace(path)


def command(args):
    try:
        p = subprocess.run(args, capture_output=True, text=True, timeout=30)
        return {'command': args, 'returncode': p.returncode, 'stdout': p.stdout, 'stderr': p.stderr}
    except (OSError, subprocess.TimeoutExpired) as error:
        return {'command': args, 'error': str(error)}


@contextlib.contextmanager
def lock(path):
    """Kernel releases this lock on death; never guess whether a PID is stale."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a+') as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(f'Another process holds {path}; not starting a duplicate.') from error
        try:
            yield
        finally:
            fcntl.flock(stream, fcntl.LOCK_UN)


def gpu_guard(device, mode):
    if device == 'cpu':
        if mode != 'cpu':
            raise RuntimeError('CPU runs require --mode cpu; no silent GPU fallback.')
        return
    mask = os.environ.get('CUDA_VISIBLE_DEVICES', '').strip()
    if not mask or mask == '-1' or ',' in mask:
        raise RuntimeError('Require exactly one allocated CUDA_VISIBLE_DEVICES device BEFORE launch. '
                           'grid_gpu=1 alone is not a verified device allocation.')
    if mode == 'scheduler':
        if not os.environ.get('JOB_ID') or not os.environ.get('V30_ALLOCATION_EVIDENCE'):
            raise RuntimeError('Scheduler mode requires JOB_ID and V30_ALLOCATION_EVIDENCE '
                               '(the verified scheduler-to-device mapping procedure).')
    elif mode == 'direct':
        if not os.environ.get('V30_DIRECT_AUTHORIZATION') or not mask.startswith('GPU-'):
            raise RuntimeError('Direct mode requires explicit project authorization and one GPU UUID.')
    else:
        raise RuntimeError('CUDA requires --mode scheduler or --mode direct.')


def hardware():
    names = ['JOB_ID', 'SGE_TASK_ID', 'QUEUE', 'NSLOTS', 'CUDA_VISIBLE_DEVICES',
             'V30_ALLOCATION_EVIDENCE', 'V30_DIRECT_AUTHORIZATION']
    return dict(host=socket.gethostname(), pid=os.getpid(), python=platform.python_version(),
                time=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
                environment={k: os.environ.get(k) for k in names},
                gpu=command(['nvidia-smi', '--query-gpu=index,uuid,name,memory.total,memory.used,utilization.gpu',
                             '--format=csv']),
                processes=command(['nvidia-smi', '--query-compute-apps=pid,gpu_uuid,used_memory', '--format=csv']))


def verify_payload():
    manifest = read(ROOT/'payload/manifest.json')
    for name, expected in manifest['files'].items():
        path = ROOT/'payload'/name
        if not path.is_file() or sha(path) != expected:
            raise RuntimeError(f'Missing or changed payload file: {path}; stage it again in a new campaign.')
    return manifest


def protocol(config):
    manifest = verify_payload()
    source = {p.name: sha(p) for p in sorted(ROOT.glob('*.py')) if not p.name.startswith('test_')}
    return {'config': config, 'source': source, 'payload': manifest}


def campaign(config):
    root = ROOT/'results'/config['campaign']
    info = protocol(config)
    signature = digest(info)
    path = root/'protocol.json'
    with lock(root/'protocol.lock'):
        if path.exists() and read(path)['signature'] != signature:
            raise RuntimeError('Code, data or configuration changed: use a new campaign name, not old checkpoints.')
        if not path.exists():
            atomic_json(path, dict(signature=signature, **info))
    return root, signature


def tasks(config):
    return [dict(id=f'{domain}_{architecture}_{control}_s{seed}', domain=domain,
                 architecture=architecture, control=control, seed=seed)
            for domain in ['historical', 'simulation']
            for architecture in ['transformer', 'mlp']
            for control in ['lambda', 'joint'] for seed in config['seeds']]


def validate_config(config):
    h = config['historical']
    dates = [h['train_cutoff'], h['validation_start'], h['validation_end'],
             *h['gate_fit'], *h['gate_tune'], *h['evaluation']]
    dates = [date.fromisoformat(d) for d in dates]
    if any(a >= b for a, b in zip(dates, dates[1:])):
        raise ValueError('Policy training, model validation, gate-fit, gate-tune and evaluation must be strictly ordered.')
    if config['risk_multiplier'] != 6:
        raise ValueError('The retained historical teacher objective uses multiplier 6; change its code for another objective.')
    if not config['seeds'] or len(set(config['seeds'])) != len(config['seeds']):
        raise ValueError('Need distinct seeds.')
    for key in ['lambda_grid', 'goal_grid']:
        if sorted(set(config[key])) != config[key] or len(config[key]) < 3:
            raise ValueError(f'{key} must contain at least three increasing values.')
    if config['lambda_grid'] != [.05, .2, 1., 5., 20.]:
        raise ValueError('V30 uses the five retained historical training lambdas; change the teacher design explicitly to vary them.')
    if not 0 <= config['goal_grid'][0] < config['goal_grid'][-1] <= 1:
        raise ValueError('Goal fractions must be in [0,1].')
    for name in ['historical', 'simulation']:
        s = config[name]
        for key in ['epochs', 'batches', 'batch_size', 'context', 'horizon', 'validation_every', 'validation_samples']:
            if int(s[key]) != s[key] or s[key] < 1:
                raise ValueError(f'{name}.{key} must be a positive integer.')
        if s['context'] > s['horizon']:
            raise ValueError('Context must not exceed the goal horizon.')
    if config['simulation']['futures_per_history'] < 2:
        raise ValueError('Need at least two independent futures per simulated history.')
    if Path(config['campaign']).name != config['campaign'] or config['campaign'] in ['', '.', '..']:
        raise ValueError('Campaign must be a simple directory name.')


def mark_complete(directory, signature, files, **extra):
    directory = Path(directory)
    atomic_json(directory/'complete.json', dict(signature=signature,
        files={str(Path(f).relative_to(directory)): sha(f) for f in files}, **extra))


def complete(directory, signature=None):
    path = Path(directory)/'complete.json'
    if not path.exists():
        return False
    meta = read(path)
    if signature is not None and meta['signature'] != signature:
        raise RuntimeError(f'Incompatible completion record: {path}')
    for name, value in meta['files'].items():
        if not (path.parent/name).exists() or sha(path.parent/name) != value:
            raise RuntimeError(f'Incomplete or changed artifact: {path.parent/name}')
    return True
