#!/usr/bin/env bash
# Read-only. Run on the CBS login node. This never reserves a GPU or submits jobs.
set -u
whoami
hostname
pwd
command -v grid_run
command -v qstat
qstat
qstat -f -q gpu.q
qconf -shgrp @gpu
qconf -srqs queueThrottle
qconf -sq gpu.q
ls -l /apps/wrappers/grid_run
for host in researchgpu02 researchgpu03 researchgpu04 researchgpu05 researchgpu06 researchgpu07; do
  printf '\nRead-only snapshot: %s\n' "$host"
  ssh -o BatchMode=yes -o ConnectTimeout=8 "$host.gsb.columbia.edu" nvidia-smi
done
