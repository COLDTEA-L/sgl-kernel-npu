#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
log_dir=${LOG_DIR:-"logs/aiv_$(date +%Y%m%d_%H%M%S)_$$"}
mkdir -p "$log_dir"
read -r -a tiers <<< "${AIV_TIERS:-1 2 4 8 16}"
for arg in "$@"; do
  case "$arg" in --dispatch-aiv*|--combine-aiv*|--no-reuse-counts*|--dispatch-dtype*|--combine-dtype*|--width*|--iterations*|--group-size*|--inject*)
    echo "suite controls $arg; use AIV_TIERS or test_distributed.py directly" >&2; exit 2;; esac
done
for cores in "${tiers[@]}"; do
  case "$cores" in 1|2|4|8|16) ;; *) echo "invalid AIV tier $cores" >&2; exit 2;; esac
  for dtype in mxfp8 bf16; do
    for reuse in 0 1; do
      mode=(); if [[ $reuse == 0 ]]; then mode=(--no-reuse-counts); fi
      for width in 65 5120; do
        timeout --kill-after=10s 900s torchrun --standalone --nproc_per_node=8 test_distributed.py \
          "$@" --dispatch-aiv "$cores" --combine-aiv "$cores" "${mode[@]}" \
          --dispatch-dtype "$dtype" --combine-dtype bf16 --group-size 4 --width "$width" \
          --iterations 6 2>&1 | tee "$log_dir/${dtype}_aiv${cores}_cache${reuse}_h${width}.log"
        grep -q '^HEP_DISTRIBUTED_PASS world=8 ' "$log_dir/${dtype}_aiv${cores}_cache${reuse}_h${width}.log"
      done
    done
  done
  for error in invalid_rank capacity combine_background; do
    timeout --kill-after=10s 600s torchrun --standalone --nproc_per_node=8 test_distributed.py \
      "$@" --dispatch-aiv "$cores" --combine-aiv "$cores" --dispatch-dtype mxfp8 --combine-dtype bf16 \
      --group-size 4 --inject "$error" 2>&1 | tee "$log_dir/aiv${cores}_${error}.log"
    grep -q "^HEP_EXPECTED_ERROR_PASS ${error}" "$log_dir/aiv${cores}_${error}.log"
  done
done
echo "EP8_AIV_SUITE_PASS logs=$log_dir"
