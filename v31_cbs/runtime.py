"""Stdlib-only safety layer for V31 (adapted from V30). GPU checks run before importing torch."""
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


class Busy(RuntimeError):
    """Another live process holds this lock."""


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
def lock(path, wait=False):
    """Kernel releases this lock on death; never guess whether a PID is stale.

    Run all workers of one campaign on the SAME node: flock on a shared filesystem
    is not guaranteed to exclude processes on different machines.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a+') as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | (0 if wait else fcntl.LOCK_NB))
        except BlockingIOError as error:
            raise Busy(f'Another process holds {path}; not starting a duplicate.') from error
        try:
            stream.seek(0)
            stream.truncate()
            stream.write(f'{socket.gethostname()} pid={os.getpid()} since={time.strftime("%Y-%m-%dT%H:%M:%S")}\n')
            stream.flush()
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
        raise RuntimeError('Require exactly one CUDA_VISIBLE_DEVICES device (a GPU UUID) BEFORE launch.')
    if mode == 'direct':
        if not os.environ.get('V31_DIRECT_AUTHORIZATION') or not mask.startswith('GPU-'):
            raise RuntimeError('Direct mode requires V31_DIRECT_AUTHORIZATION and one GPU UUID mask '
                               '(use start_worker.sh, which sets both).')
    elif mode == 'scheduler':
        if not os.environ.get('JOB_ID') or not os.environ.get('V31_ALLOCATION_EVIDENCE'):
            raise RuntimeError('Scheduler mode requires JOB_ID and V31_ALLOCATION_EVIDENCE.')
    else:
        raise RuntimeError('CUDA requires --mode direct or --mode scheduler.')


def hardware():
    names = ['JOB_ID', 'QUEUE', 'NSLOTS', 'CUDA_VISIBLE_DEVICES', 'V31_DIRECT_AUTHORIZATION', 'V31_WORKER']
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
            raise RuntimeError(f'Missing or changed payload file: {path}.')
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
    with lock(root/'protocol.lock', wait=True):
        if path.exists() and read(path)['signature'] != signature:
            raise RuntimeError('Code, data or configuration changed since this campaign started: '
                               'use a new campaign name, never mix checkpoints across versions.')
        if not path.exists():
            atomic_json(path, dict(signature=signature, **info))
    return root, signature


def arm_spec(config, name):
    spec = dict(config['arms'][name])
    spec['arm'] = name
    return spec


def tasks(config):
    """Block 0 (re-evaluate V30, no training) first, then fits ordered seed -> fold -> arm,
    so that complete matched sets arrive as early as possible."""
    out = []
    if config['v30'].get('enabled', True):
        for architecture in config['v30'].get('architectures', ['transformer', 'mlp']):
            for control in config['v30'].get('controls', ['lambda', 'joint']):
                for seed in config['v30']['seeds']:
                    arm = ('tf_' if architecture == 'transformer' else 'mlp_') + control
                    out.append(dict(id=f'v30eval_{architecture}_{control}_s{seed}', kind='v30eval',
                                    v30_fit=f'historical_{architecture}_{control}_s{seed}', seed=seed,
                                    fold='v30', architecture=architecture, use_lambda=True,
                                    use_rtg=control == 'joint', label='return', loss='imitation', arm=arm))
    for seed in config['seeds']:
        for fold in config['folds']:
            for arm in config['arm_order']:
                spec = arm_spec(config, arm)
                out.append(dict(id=f'{fold["name"]}_{arm}_s{seed}', kind='fit', fold=fold['name'],
                                seed=seed, **spec))
    return out


def validate_config(config):
    if Path(config['campaign']).name != config['campaign'] or config['campaign'] in ['', '.', '..']:
        raise ValueError('Campaign must be a simple directory name.')
    if config['risk_multiplier'] != 6:
        raise ValueError('The retained teacher objective uses multiplier 6.')
    if not config['seeds'] or len(set(config['seeds'])) != len(config['seeds']):
        raise ValueError('Need distinct seeds.')
    if sorted(config['arm_order']) != sorted(config['arms']):
        raise ValueError('arm_order must list every arm exactly once.')
    for name, arm in config['arms'].items():
        if arm['label'] not in ['return', 'variance'] or arm['loss'] not in ['imitation', 'hindsight']:
            raise ValueError(f'Unknown label/loss in arm {name}.')
        if not (arm['use_lambda'] or arm['use_rtg']):
            raise ValueError(f'Arm {name} conditions on nothing.')
        if arm['label'] == 'variance' and not arm['use_rtg']:
            raise ValueError('A variance label needs the goal slot (use_rtg).')
    names = [f['name'] for f in config['folds']]
    if len(set(names)) != len(names):
        raise ValueError('Fold names must be unique.')
    for f in config['folds']:
        d = [date.fromisoformat(f[k]) for k in ['train_cutoff', 'validation_start', 'validation_end',
                                                 'test_start', 'test_end']]
        if any(a >= b for a, b in zip(d, d[1:])):
            raise ValueError(f'Fold {f["name"]}: train < validation < test dates must be strictly ordered.')
    s = config['historical']
    for key in ['epochs', 'batches', 'batch_size', 'context', 'horizon', 'validation_every', 'validation_samples']:
        if int(s[key]) != s[key] or s[key] < 1:
            raise ValueError(f'historical.{key} must be a positive integer.')
    lams = config['dense_lambdas']
    if sorted(lams) != lams or lams[0] <= 0:
        raise ValueError('dense_lambdas must be positive and increasing.')
    train = config['train_lambdas']
    if lams[0] < train[0] - 1e-12 or lams[-1] > train[-1] + 1e-12:
        raise ValueError('Dense lambdas must stay inside the trained lambda range; beyond it, controllers use cash.')
    c = config['controllers']
    for lam in c['cash_only_lambdas'] + [c['start_lambda'], c['exante_lambda']]:
        if not train[0] <= lam <= train[-1]:
            raise ValueError('Controller lambdas must lie in the trained range.')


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
