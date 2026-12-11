#!/usr/bin/env bash
# Launch ONE V31 worker on ONE physical GPU of the node you are logged into.
# Run on the GPU node (e.g. after `ssh researchgpu06.gsb.columbia.edu`), inside the project dir.
#
#   export V31_DIRECT_AUTHORIZATION="User confirmed team permission to share occupied GPUs"
#   ./start_worker.sh 4            # worker named w4 on physical GPU 4
#   ./start_worker.sh 4 w4b        # a second worker on the same GPU (if it has room)
#   ./start_worker.sh 4 pilot      # 32-update pilot + 5-session evaluation check instead of a worker
#
# The worker runs the whole plan task by task (prepare -> fit -> evaluate), skips tasks that are
# complete or claimed by another worker, survives SSH disconnection (nohup), and exports the
# compact results automatically when the last task finishes.
# ALL workers of the campaign must run on the SAME node (the task locks are node-local).
set -euo pipefail
cd "$(dirname "$0")"
INDEX="${1:?Usage: ./start_worker.sh GPU_INDEX [WORKER_NAME|pilot]}"
NAME="${2:-w$INDEX}"
MIN_FREE_MIB="${MIN_FREE_MIB:-4000}"
PY="${PYTHON:-.venv/bin/python}"
CONFIG="${CONFIG:-config.json}"
: "${V31_DIRECT_AUTHORIZATION:?First run: export V31_DIRECT_AUTHORIZATION=\"<basis for direct GPU use, e.g. team sharing permission>\"}"

[[ -x "$PY" ]] || { echo "No Python at $PY (see README: link or create .venv)"; exit 1; }
UUID=$(nvidia-smi -i "$INDEX" --query-gpu=uuid --format=csv,noheader | tr -d ' ')
[[ "$UUID" == GPU-* ]] || { echo "Could not read the UUID of GPU $INDEX on $(hostname)"; exit 1; }
FREE=$(nvidia-smi -i "$INDEX" --query-gpu=memory.free --format=csv,noheader,nounits | tr -d ' ')
echo "Host $(hostname)  GPU $INDEX  $UUID  free ${FREE} MiB"
nvidia-smi -i "$INDEX"
if (( FREE < MIN_FREE_MIB )); then
  echo "Refusing: only ${FREE} MiB free on GPU $INDEX (need ${MIN_FREE_MIB}). Pick another GPU."; exit 1
fi

mkdir -p logs
PIDFILE="logs/worker-$NAME.pid"
if [[ -f "$PIDFILE" ]] && ps -p "$(cat "$PIDFILE")" > /dev/null 2>&1; then
  echo "Worker $NAME is already running (pid $(cat "$PIDFILE")). Not starting a duplicate."; exit 1
fi

export CUDA_VISIBLE_DEVICES="$UUID" V31_WORKER="$NAME"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 CUBLAS_WORKSPACE_CONFIG=:4096:8 MPLBACKEND=Agg
STAMP=$(date +%Y%m%d-%H%M%S)
if [[ "$NAME" == pilot ]]; then
  TASK="${PILOT_TASK:-f2023_tf_joint_s42}"
  LOG="logs/pilot-$STAMP.log"
  nohup "$PY" -u run.py pilot --config "$CONFIG" --id "$TASK" --device cuda --mode direct > "$LOG" 2>&1 < /dev/null &
else
  LOG="logs/worker-$NAME-$STAMP.log"
  nohup "$PY" -u run.py worker --config "$CONFIG" --device cuda --mode direct > "$LOG" 2>&1 < /dev/null &
fi
PID=$!
echo "$PID" > "$PIDFILE"
printf '%s\t%s\t%s\tgpu%s\t%s\tpid %s\t%s\n' "$STAMP" "$NAME" "$(hostname)" "$INDEX" "$UUID" "$PID" "$LOG" >> logs/workers.tsv
echo
echo "Started $NAME: pid $PID on $(hostname) GPU $INDEX"
echo "Log:     $LOG"
echo "Follow:  tail -f $LOG      (Ctrl+C stops viewing, not the worker)"
