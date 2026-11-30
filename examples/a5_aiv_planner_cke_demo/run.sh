#!/usr/bin/env bash
set -euo pipefail
demo_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
binary=${DEMO_BINARY:-"${demo_dir}/build/aiv_cke_demo"}
device=${1:-0}
die=${2:-0}
log_root=${LOG_DIR:-"${demo_dir}/logs/$(date +%Y%m%d_%H%M%S)_$$"}
mkdir -p "${log_root}"
test -x "${binary}"
"${binary}" --check-runtime | tee "${log_root}/abi.log"
for mode in gate plan copy; do
  timeout --kill-after=5s 120s "${binary}" --device "${device}" --die "${die}" \
    --mode "${mode}" --iterations 24 --hold-gate 2>&1 | tee "${log_root}/${mode}.log"
  grep -q '^GATE_HELD PASS' "${log_root}/${mode}.log"
  grep -q '^RESULT PASS' "${log_root}/${mode}.log"
done
echo "SUITE PASS logs=${log_root}"
