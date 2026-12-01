#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
log_dir=${LOG_DIR:-"logs/aiv_bench_$(date +%Y%m%d_%H%M%S)_$$"}
mkdir -p "$log_dir"
read -r -a tiers <<< "${AIV_TIERS:-1 2 4 8 16}"
read -r -a dtypes <<< "${DISPATCH_DTYPES:-mxfp8 bf16}"
for arg in "$@"; do
  case "$arg" in --dispatch-aiv*|--combine-aiv*|--no-reuse-counts*|--dispatch-dtype*|--output*)
    echo "sweep controls $arg; use AIV_TIERS/DISPATCH_DTYPES or benchmark_fused.py directly" >&2; exit 2;; esac
done
for dtype in "${dtypes[@]}"; do
  case "$dtype" in mxfp8|bf16) ;; *) echo "unsupported sweep dtype" >&2; exit 2;; esac
  for cores in "${tiers[@]}"; do
    case "$cores" in 1|2|4|8|16) ;; *) echo "invalid AIV tier $cores" >&2; exit 2;; esac
    for reuse in 0 1; do
      mode=(); if [[ $reuse == 0 ]]; then mode=(--no-reuse-counts); fi
      result="$log_dir/${dtype}_aiv${cores}_cache${reuse}.json"
      timeout --kill-after=15s 1800s torchrun --standalone --nproc_per_node=8 benchmark_fused.py \
        "$@" --dispatch-aiv "$cores" --combine-aiv "$cores" --dispatch-dtype "$dtype" "${mode[@]}" \
        --output "$result" 2>&1 | tee "${result%.json}.log"
      grep -q '^HEP_BENCH_RESULT ' "${result%.json}.log"
    done
  done
done
python3 summarize_aiv.py "$log_dir" --output "$log_dir/summary.csv"
echo "HEP_AIV_BENCH_COMPLETE logs=$log_dir"
