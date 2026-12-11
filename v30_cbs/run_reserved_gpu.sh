#!/usr/bin/env bash
# Conservative fallback for CBS's count-only GPU scheduling. Reserves ALL EIGHT
# GPUs on a known A40 node but runs ONE worker. This is deliberately inefficient;
# replace with site-supported per-device binding when available, not idle polling
# while reserving only one device. Existing direct processes are never displaced.
set -euo pipefail
umask 077
cd /shared/share_mala/ymz2108/lambda-dt-v30
: "${JOB_ID:?Submit this script through grid_run, not direct SSH}"
command -v timeout >/dev/null
mkdir -p logs
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export MPLBACKEND=Agg
export V30_RESERVED_JOB="$JOB_ID"

# This launcher is shell-only so it does not invalidate the scientific source
# fingerprint or the completed data preparation.
exec .venv/bin/python -u - <<'PY'
import csv
import json
import os
from pathlib import Path
import re
import signal
import socket
import subprocess
import sys
import time

from runtime import atomic_json, complete, read, tasks

root = Path.cwd()
job = os.environ['JOB_ID']
started = time.monotonic()
deadline = started + 21*3600
stop = False

def stopping(*_):
    global stop
    stop = True

signal.signal(signal.SIGTERM, stopping)
signal.signal(signal.SIGINT, stopping)

def output(*args):
    return subprocess.check_output(args, text=True, timeout=30)

host = socket.gethostname().split('.')[0]
if host not in ['researchgpu04', 'researchgpu05']:
    raise RuntimeError(f'Unexpected host {host}; no GPU selected.')
job_info = output('qstat', '-j', job)
resources = next((x for x in job_info.splitlines() if x.startswith('hard resource_list:')), '')
if not re.search(r'(?:[\s,])gpu=8(?:[\s,]|$)', resources):
    raise RuntimeError('This launcher requires --grid_gpu=8, not --grid_gpu=1.')
host_info = output('qconf', '-se', host+'.grid.gsb')
host_info = host_info.replace('\\\n', ' ')
complex_values = next((x for x in host_info.splitlines() if x.startswith('complex_values')), '')
if not re.search(r'(?:[\s,])gpu=8(?:[\s,]|$)', complex_values):
    raise RuntimeError('Cannot verify host GPU consumable capacity equals 8. No training started. '
                       'Inspect qconf -se '+host+'.grid.gsb; do not bypass this check.')

inventory = list(csv.reader(output('nvidia-smi', '--query-gpu=index,uuid,name', '--format=csv,noheader').splitlines()))
if len(inventory) != 8 or any('A40' not in row[2] for row in inventory):
    raise RuntimeError('Expected eight A40 GPUs. No training started.')

def candidates():
    occupied = set()
    for row in csv.reader(output('nvidia-smi', '--query-compute-apps=gpu_uuid,pid', '--format=csv,noheader').splitlines()):
        if len(row) >= 2:
            occupied.add(row[0].strip())
    rows = csv.reader(output('nvidia-smi', '--query-gpu=uuid,memory.used,utilization.gpu',
                             '--format=csv,noheader,nounits').splitlines())
    return {row[0].strip() for row in rows if len(row) == 3 and row[0].strip() not in occupied
            and float(row[1]) <= 256 and float(row[2]) <= 5}

print(f'Job {job}, host {host}: verified reservation of all eight configured GPU resources.', flush=True)
print('One worker only. Existing direct processes are never killed or shared.', flush=True)
chosen = None
wait_end = time.monotonic()+15*60
while time.monotonic() < wait_end and not stop:
    first = candidates()
    time.sleep(10)
    stable = first & candidates()
    if stable:
        chosen = sorted(stable)[0]
        break
    print('No unoccupied GPU despite reservation; waiting, at most 15 minutes.', flush=True)
    time.sleep(20)
if chosen is None or stop:
    print('No device selected. Releasing reservation; no model launched. Exit 75 means resumable.', flush=True)
    sys.exit(75)

os.environ['CUDA_VISIBLE_DEVICES'] = chosen
os.environ['V30_ALLOCATION_EVIDENCE'] = (
    f'Job {job}: gpu=8 reserved; {host} host consumable gpu=8; eight physical A40s verified; '
    f'one worker on {chosen}, with no existing compute process in two snapshots. '
    'This is a whole-GPU-pool reservation, not a discovered single-GPU scheduler binding.')
config = read('config.json')
campaign = root/'results'/config['campaign']
record = root/'logs'/f'reserved-job-{job}.json'
atomic_json(record, dict(job=job, host=host, gpu_uuid=chosen, worker_pid=os.getpid(),
    reservation='8 GPUs, one worker', queued_at_unknown=True, tasks=tasks(config)))

def run(arguments, name):
    remaining = int(deadline-time.monotonic())
    if stop or remaining < 300:
        sys.exit(75)
    path = root/'logs'/f'{name}-job-{job}-{time.time_ns()}.log'
    command = ['timeout', '--signal=TERM', '--kill-after=180s', str(remaining),
               str(root/'.venv/bin/python'), '-u', 'run.py', *arguments]
    print(f'Starting {name}; log: {path}', flush=True)
    with path.open('w') as stream:
        child = subprocess.Popen(command, stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
        signaled = False
        while child.poll() is None:
            if stop and not signaled:
                os.killpg(child.pid, signal.SIGTERM)
                signaled = True
            time.sleep(2)
        code = child.returncode
    print(f'{name}: exit {code}', flush=True)
    if code:
        print(f'Stopping campaign. Inspect {path}; completed work is preserved.', flush=True)
        sys.exit(code if 0 < code < 256 else 1)

for domain in ['historical', 'simulation']:
    if not complete(campaign/'prepared'/domain):
        raise RuntimeError(f'{domain} preparation is not verified complete; not rebuilding it here.')

pilot_id = f'historical_transformer_joint_s{config["seeds"][0]}'
run(['pilot', '--id', pilot_id, '--device', 'cuda', '--mode', 'scheduler'], 'pilot')
if not complete(campaign/'pilots'/pilot_id):
    raise RuntimeError('Pilot did not produce a verified completion record.')
print('Pilot passed. Starting full configured training/evaluation tasks sequentially.', flush=True)
for task in tasks(config):
    run(['task', '--id', task['id'], '--device', 'cuda', '--mode', 'scheduler'], task['id'])
run(['export'], 'export')
print('All configured tasks and export completed. Check the export coverage report.', flush=True)
PY
