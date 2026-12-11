#!/usr/bin/env bash
# Gracefully stop a worker started by start_worker.sh (run on the same GPU node).
# SIGTERM makes the current fit save a checkpoint first; restarting the worker resumes from it.
#   ./stop_worker.sh w4
set -euo pipefail
cd "$(dirname "$0")"
NAME="${1:?Usage: ./stop_worker.sh WORKER_NAME   (see logs/workers.tsv)}"
PIDFILE="logs/worker-$NAME.pid"
[[ -f "$PIDFILE" ]] || { echo "No pid file $PIDFILE"; exit 1; }
PID=$(cat "$PIDFILE")
if ps -p "$PID" -o user= | grep -qx "$(whoami)"; then
  kill -TERM "$PID" && echo "Sent SIGTERM to $NAME (pid $PID); waiting up to 90 s for a clean exit..."
  for _ in $(seq 90); do ps -p "$PID" > /dev/null 2>&1 || { echo "Stopped."; exit 0; }; sleep 1; done
  # All result files are written atomically and fits checkpoint every 32 updates, so a hard stop is safe:
  # at most the task in progress is redone by a worker later.
  kill -KILL "$PID" && echo "Still running after 90 s; sent SIGKILL. Stopped."
else
  echo "Process $PID is not running (or is not yours); nothing to stop."
fi
