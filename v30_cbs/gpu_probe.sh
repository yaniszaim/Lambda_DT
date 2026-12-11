#!/usr/bin/env bash
# Submit this harmless probe before training. It creates no CUDA contexts.
set -euo pipefail
hostname
date -u
printf 'JOB_ID=%s QUEUE=%s NSLOTS=%s CUDA_VISIBLE_DEVICES=%s\n' "${JOB_ID:-unset}" "${QUEUE:-unset}" "${NSLOTS:-unset}" "${CUDA_VISIBLE_DEVICES:-unset}"
nvidia-smi
printf '\nGPU-related scheduler variables (not the full environment):\n'
env | grep -E '^(SGE_HGR_|CUDA_VISIBLE_DEVICES|GPU_DEVICE|GPU_ID|GPU_UUID|NVIDIA_VISIBLE_DEVICES)=' || true
