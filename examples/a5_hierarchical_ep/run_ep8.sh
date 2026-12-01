#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
log_dir=${LOG_DIR:-"logs/ep8_$(date +%Y%m%d_%H%M%S)_$$"}
mkdir -p "$log_dir"
# Extra arguments are forwarded, e.g. --dies 0,0,0,0,1,1,1,1 or a verified manifest.
for group in 1 8 4 2; do
  group_args=()
  for arg in "$@"; do
    # Singleton logical groups have no non-self fanout/gather to split.
    if [[ $group == 1 && $arg == --require-multipath ]]; then continue; fi
    group_args+=("$arg")
  done
  timeout --kill-after=10s 600s torchrun --standalone --nproc_per_node=8 test_distributed.py \
    --group-size "$group" --ranks-per-node 8 "${group_args[@]}" 2>&1 | tee "$log_dir/group_${group}.log"
  grep -q '^HEP_DISTRIBUTED_PASS world=8 ' "$log_dir/group_${group}.log"
done
for error in invalid_rank capacity combine_background; do
  timeout --kill-after=10s 600s torchrun --standalone --nproc_per_node=8 test_distributed.py \
    --group-size 4 --inject "$error" "$@" 2>&1 | tee "$log_dir/${error}.log"
  grep -q "^HEP_EXPECTED_ERROR_PASS ${error}" "$log_dir/${error}.log"
done
echo "EP8_SUITE_PASS logs=$log_dir"
