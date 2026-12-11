#!/usr/bin/env bash
# Launch the V32 simulator half on this Mac: N single-thread workers at low priority (nice 10),
# kept awake with caffeinate until every worker exits. Re-running resumes; finished tasks are skipped.
#   ./start_local.sh 5
set -euo pipefail
cd "$(dirname "$0")"
N="${1:-5}"
PY="${PYTHON:-/opt/anaconda3/bin/python}"
mkdir -p logs
STAMP=$(date +%Y%m%d-%H%M%S)
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
nohup caffeinate -i bash -c "
for i in \$(seq 1 $N); do
  SIM_WORKER=w\$i nice -n 10 '$PY' -u run_sim.py worker > logs/sim-w\$i-$STAMP.log 2>&1 &
done
wait
'$PY' run_sim.py status > logs/sim-final-status-$STAMP.txt 2>&1
" > logs/sim-launcher-$STAMP.log 2>&1 &
echo $! > logs/sim-launcher.pid
echo "Started $N simulator workers (launcher pid $(cat logs/sim-launcher.pid)); logs in v32/sim/logs/"
