#!/usr/bin/env bash
# Fail closed. Replace this only after CBS confirms the per-job allocation mapping.
# Do not populate CUDA_VISIBLE_DEVICES by polling for an idle GPU.
: "${JOB_ID:?This script is for scheduler-managed jobs only}"
: "${CUDA_VISIBLE_DEVICES:?CBS must provide a verified allocated device mask; grid_gpu=1 is not enough}"
: "${V30_ALLOCATION_EVIDENCE:?Describe the verified scheduler allocation mapping procedure}"
if [[ "$CUDA_VISIBLE_DEVICES" == *,* || "$CUDA_VISIBLE_DEVICES" == '-1' ]]; then
  printf '%s\n' 'Expected exactly one allocated GPU; refusing to choose GPU 0.' >&2
  exit 1
fi
