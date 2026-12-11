#!/bin/zsh
# Stop all V33 workers cleanly: SIGTERM makes a running fit save a resumable checkpoint first.
# Restart with ./start_local.sh N (finished work is skipped; fits resume from their checkpoint).
U=$(id -u)
pgrep -u "$U" -f "run.py worker" >/dev/null || { echo "no V33 workers running"; exit 0; }
echo "stopping: $(pgrep -u "$U" -f 'run.py worker' | tr '\n' ' ')"
pkill -TERM -u "$U" -f "run.py worker"
for i in $(seq 1 90); do sleep 1; pgrep -u "$U" -f "run.py worker" >/dev/null || { echo "stopped"; exit 0; }; done
echo "still running after 90 s; forcing"; pkill -KILL -u "$U" -f "run.py worker"; echo "stopped"
