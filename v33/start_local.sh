#!/bin/zsh
# Start N single-threaded V33 workers at low priority, kept awake by caffeinate (resumes finished work).
# Usage: ./start_local.sh 5 [config.json]
N=${1:-5}; CFG=${2:-config.json}
cd "$(dirname "$0")"; mkdir -p logs
for i in $(seq 1 $N); do
  TS=$(date +%Y%m%d-%H%M%S)
  V33_WORKER=w$i OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    nohup caffeinate -i nice -n 10 /opt/anaconda3/bin/python run.py worker --config "$CFG" > "logs/worker-w$i-$TS.log" 2>&1 &
  echo "started worker w$i (log logs/worker-w$i-$TS.log)"
  sleep 2
done
