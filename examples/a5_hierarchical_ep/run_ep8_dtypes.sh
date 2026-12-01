#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
log_dir=${LOG_DIR:-"logs/dtypes_$(date +%Y%m%d_%H%M%S)_$$"}
mkdir -p "$log_dir"
# Target prefill types only. FP32 APIs remain available; no FP32 NPU test here.
for dtype in mxfp8 bf16; do
  LOG_DIR="$log_dir/$dtype" bash run_ep8.sh --dispatch-dtype "$dtype" --combine-dtype bf16 "$@"
  timeout --kill-after=10s 900s torchrun --standalone --nproc_per_node=8 test_distributed.py \
    --group-size 4 --iterations 100 --dispatch-dtype "$dtype" --combine-dtype bf16 "$@" \
    2>&1 | tee "$log_dir/${dtype}_100.log"
  grep -q '^HEP_DISTRIBUTED_PASS world=8 ' "$log_dir/${dtype}_100.log"
  timeout --kill-after=10s 900s torchrun --standalone --nproc_per_node=8 test_distributed.py \
    --group-size 8 --tokens 8 --width 5120 --dispatch-dtype "$dtype" --combine-dtype bf16 "$@" \
    2>&1 | tee "$log_dir/${dtype}_5120.log"
  grep -q '^HEP_DISTRIBUTED_PASS world=8 ' "$log_dir/${dtype}_5120.log"
done
for width in 65 5120; do
  timeout --kill-after=10s 600s torchrun --standalone --nproc_per_node=8 test_distributed.py \
    --group-size 4 --width "$width" --dispatch-dtype mxfp8 --combine-dtype bf16 --prequantized "$@" \
    2>&1 | tee "$log_dir/prequantized_${width}.log"
  grep -q '^HEP_DISTRIBUTED_PASS world=8 ' "$log_dir/prequantized_${width}.log"
done
echo "EP8_DTYPE_SUITE_PASS logs=$log_dir"
