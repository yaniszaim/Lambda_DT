#!/usr/bin/env bash
# Read-only GPU survey. Run on the CBS LOGIN node (or any node that can ssh to the GPU nodes).
# It never reserves, launches or kills anything.
#
#   ./gpu_status.sh                         # default nodes 04-07
#   NODES="researchgpu06 researchgpu07" ./gpu_status.sh
#
# Columns: node, GPU index, model, memory used / total (MiB), free (MiB), utilization %,
# number of compute processes, and a hint. "idle" = no processes and <1 GiB used.
# A snapshot is not a reservation: re-check on the node right before launching.
set -u
NODES="${NODES:-researchgpu04 researchgpu05 researchgpu06 researchgpu07}"
printf '%-14s %3s %-22s %13s %9s %5s %5s  %s\n' node gpu model used/total free util procs hint
for host in $NODES; do
  out=$(ssh -o ConnectTimeout=8 -o StrictHostKeyChecking=accept-new "$host.gsb.columbia.edu" \
        'nvidia-smi --query-gpu=index,uuid,name,memory.used,memory.total,utilization.gpu --format=csv,noheader,nounits;
         echo "@@APPS@@";
         nvidia-smi --query-compute-apps=gpu_uuid,pid,used_memory --format=csv,noheader,nounits' 2>&1)
  if [[ $? -ne 0 || "$out" != *"@@APPS@@"* ]]; then
    printf '%-14s unreachable or no nvidia-smi: %s\n' "$host" "$(echo "$out" | head -1)"
    continue
  fi
  echo "$out" | awk -v host="$host" -F', *' '
    /@@APPS@@/ {apps=1; next}
    !apps { idx[$2]=$1; name[$2]=$3; used[$2]=$4; total[$2]=$5; util[$2]=$6; order[++n]=$2; next }
    apps && NF>=2 { procs[$1]++ }
    END {
      for (i=1;i<=n;i++) { u=order[i]; p=(u in procs)?procs[u]:0; free=total[u]-used[u];
        hint = (p==0 && used[u]<1024) ? "idle" : (free>=8000 && util[u]<50 ? "shareable?" : "busy");
        printf "%-14s %3s %-22s %6s/%-6s %9s %5s %5s  %s\n", host, idx[u], substr(name[u],1,22), used[u], total[u], free, util[u], p, hint }
    }'
done
cat <<'EOF'

How to choose: prefer "idle". If none, a GPU with >=8 GB free and low utilization can be shared
ONLY under your team's sharing arrangement (V30 ran this way on researchgpu06). Each V31 worker
needs about 1-2 GB of GPU memory. Never kill other users' processes.
Then:  ssh <node>.gsb.columbia.edu  and run ./start_worker.sh <gpu index> there.
EOF
