#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
log_dir=${LOG_DIR:-"logs/dtypes_$(date +%Y%m%d_%H%M%S)_$$"}
mkdir -p "$log_dir"
# Covers all four group layouts and both distributed error cases.
LOG_DIR="$log_dir/mxfp8_bf16" bash run_ep8.sh --dispatch-dtype mxfp8 --combine-dtype bf16 "$@"
for pair in fp32:bf16 bf16:fp32 bf16:bf16 mxfp8:fp32; do
  dispatch=${pair%:*}
  combine=${pair#*:}
  timeout --kill-after=10s 600s torchrun --standalone --nproc_per_node=8 test_distributed.py \
    --group-size 4 --dispatch-dtype "$dispatch" --combine-dtype "$combine" "$@" \
    2>&1 | tee "$log_dir/${dispatch}_${combine}.log"
  grep -q '^HEP_DISTRIBUTED_PASS world=8 ' "$log_dir/${dispatch}_${combine}.log"
done
# Three MX groups require an even-padded four-byte scale row.
timeout --kill-after=10s 600s torchrun --standalone --nproc_per_node=8 test_distributed.py \
  --group-size 4 --width 65 --dispatch-dtype mxfp8 --combine-dtype bf16 --prequantized "$@" \
  2>&1 | tee "$log_dir/prequantized_tail.log"
grep -q '^HEP_DISTRIBUTED_PASS world=8 ' "$log_dir/prequantized_tail.log"
echo "EP8_DTYPE_SUITE_PASS logs=$log_dir"
