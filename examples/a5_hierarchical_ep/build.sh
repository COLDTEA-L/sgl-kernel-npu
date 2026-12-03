#!/usr/bin/env bash
set -euo pipefail
source_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
output_dir=${BUILD_DIR:-"${source_dir}/build"}
mkdir -p "${output_dir}"
case ${HEP_PAYLOAD_IMPL:-vector} in
  vector) payload_define=-DHEP_VECTOR_PAYLOAD=1 ;;
  scalar) payload_define=-DHEP_VECTOR_PAYLOAD=0 ;;
  *) echo "HEP_PAYLOAD_IMPL must be vector or scalar" >&2; exit 1 ;;
esac
g++ -std=c++17 -O2 -Wall -Wextra -Werror "${source_dir}/test_core.cc" -o "${output_dir}/test_core"
"${output_dir}/test_core" ${HEP_TEST_LEGACY_FP32:+--legacy-fp32}
g++ -std=c++17 -O2 -Wall -Wextra -Werror "${source_dir}/test_parallel.cc" -o "${output_dir}/test_parallel"
g++ -std=c++17 -O2 -ffp-contract=off -Wall -Wextra -Werror "${source_dir}/test_payload_pipeline.cc" -o "${output_dir}/test_payload_pipeline"
"${output_dir}/test_payload_pipeline"
"${output_dir}/test_parallel"
g++ -std=c++17 -O2 -Wall -Wextra -Werror "${source_dir}/test_channel_protocol.cc" -o "${output_dir}/test_channel_protocol"
"${output_dir}/test_channel_protocol"
g++ -std=c++17 -O2 -Wall -Wextra -Werror "${source_dir}/test_global_plan.cc" -o "${output_dir}/test_global_plan"
"${output_dir}/test_global_plan"
g++ -std=c++17 -O2 -Wall -Wextra -Werror "${source_dir}/test_helper_plan.cc" -o "${output_dir}/test_helper_plan"
"${output_dir}/test_helper_plan"
g++ -std=c++17 -O2 -Wall -Wextra -Werror "${source_dir}/test_fast_plan.cc" -o "${output_dir}/test_fast_plan"
"${output_dir}/test_fast_plan"
g++ -std=c++17 -O2 -Wall -Wextra -Werror -DHEP_TEST_COMPACT_PLAN "${source_dir}/test_core.cc" -o "${output_dir}/test_compact_dispatch"
"${output_dir}/test_compact_dispatch"
echo "COMPACT_DISPATCH_COMBINE_PASS (CPU payload oracle; no AIV timing)"
g++ -std=c++17 -O2 -Wall -Wextra -Werror "${source_dir}/test_matrix.cc" -o "${output_dir}/test_matrix"
"${output_dir}/test_matrix"
g++ -std=c++17 -O2 -Wall -Wextra -Werror "${source_dir}/test_self_copy.cc" -o "${output_dir}/test_self_copy"
"${output_dir}/test_self_copy"
g++ -std=c++17 -O2 -Wall -Wextra -Werror "${source_dir}/test_indexed_plan.cc" -o "${output_dir}/test_indexed_plan"
"${output_dir}/test_indexed_plan"
g++ -std=c++17 -O2 -Wall -Wextra -Werror "${source_dir}/test_metadata_stores.cc" -o "${output_dir}/test_metadata_stores"
"${output_dir}/test_metadata_stores"
g++ -std=c++17 -O2 -Wall -Wextra -Werror -DHEP_TEST_INDEXED "${source_dir}/test_payload_pipeline.cc" -o "${output_dir}/test_indexed_payload"
"${output_dir}/test_indexed_payload"
echo "INDEXED_PAYLOAD_PASS (CPU equivalence; no NPU execution)"
g++ -std=c++17 -O2 -Wall -Wextra -Werror "${source_dir}/test_transport.cc" -o "${output_dir}/test_transport"
"${output_dir}/test_transport"
python3 "${source_dir}/test_planner_timing.py"
python3 "${source_dir}/test_matrix_audit.py"
python3 "${source_dir}/test_restore_routes.py"
python3 "${source_dir}/test_matrix_tools.py"
python3 "${source_dir}/test_tools.py"
python3 "${source_dir}/test_moe_baseline_report.py"
python3 "${source_dir}/test_real_moe_routes.py"
python3 "${source_dir}/test_vllm_replay_contract.py"
python3 "${source_dir}/test_native_replay_runtime.py"
python3 "${source_dir}/test_moe_stage_timing.py"
if python3 -c 'import torch' >/dev/null 2>&1; then
  g++ -std=c++17 -O2 -fPIC -shared "${source_dir}/test_codec.cc" -o "${output_dir}/libtest_codec.so"
  python3 "${source_dir}/test_codec.py" "${output_dir}/libtest_codec.so"
  python3 "${source_dir}/test_replay_numeric.py"
else
  echo "TORCH_BF16_ORACLE SKIPPED (CPU PyTorch unavailable; C++ codec tests still run)"
fi
if [[ ${1:-} == --cpu-only ]]; then exit 0; fi
cann_root=$(readlink -f "${ASCEND_HOME_PATH:-/usr/local/Ascend/cann}")
compiler="${cann_root}/bin/bisheng"
ascendc_root=${ASCENDC_INCLUDE_PATH:-"${cann_root}/compiler/tikcpp/tikcfw"}
if [[ ! -f "$ascendc_root/kernel_operator.h" ]]; then
  ascendc_root="${cann_root}/compiler/ascendc/include/basic_api"
fi
if [[ ! -f "$ascendc_root/kernel_operator.h" ]]; then
  echo "AscendC headers missing; set ASCENDC_INCLUDE_PATH to this CANN installation's kernel_operator.h directory" >&2
  exit 1
fi
export LD_LIBRARY_PATH="${cann_root}/lib64:${LD_LIBRARY_PATH:-}"
"${compiler}" --version
"${compiler}" -xcce --cce-aicore-arch=dav-c310-vec -std=c++17 -O2 -fPIC \
  "${payload_define}" -DREGISTER_BASE -DNPU_ARCH=3510 -I"${ascendc_root}" -I"${ascendc_root}/interface" -I"${ascendc_root}/impl" -I"${source_dir}" -I"${cann_root}/include" \
  -I"${cann_root}/pkg_inc" -I"${cann_root}/pkg_inc/runtime" -I"${cann_root}/pkg_inc/runtime/runtime" \
  -mllvm -cce-aicore-dcci-insert-for-scalar=false \
  -c "${source_dir}/device.cpp" -o "${output_dir}/device.o"
"${compiler}" -shared --cce-fatobj-link "${output_dir}/device.o" \
  -L"${cann_root}/lib64" -lruntime -lascendcl -o "${output_dir}/libhep_device.so"
g++ -std=c++17 -O2 -fPIC -shared -Wall -Wextra -Werror \
  "${payload_define}" -I"${source_dir}" -isystem "${cann_root}/include" \
  -isystem "${cann_root}/include/hccl" -isystem "${cann_root}/include/hcomm" \
  -isystem "${cann_root}/include/hcomm/ccu" -isystem "${cann_root}/pkg_inc/hcomm/ccu" \
  "${source_dir}/runtime.cc" -L"${output_dir}" -lhep_device \
  -L"${cann_root}/lib64" -lhcomm -lhccl -lascendcl -lruntime -lc_sec -pthread \
  -Wl,-rpath,'$ORIGIN' -Wl,-rpath,"${cann_root}/lib64" -o "${output_dir}/libhierarchical_ep.so"
python3 - "${output_dir}/libhierarchical_ep.so" "${HEP_PAYLOAD_IMPL:-vector}" <<'PY'
import ctypes, sys
import re, subprocess
symbols = subprocess.check_output(['nm', '-D', '--undefined-only', sys.argv[1]], text=True)
unsupported_sub = re.findall(r'\bCcu\w*Sub\w*', symbols)
if unsupported_sub:
    raise RuntimeError(f'CCU SUB imports rejected by CANN 9.3 GetInstrCount: {unsupported_sub}')
unsupported_control = re.findall(r'\bCcu(?:While\w*|DoWhile\w*|IfBeginVar)\b', symbols)
if unsupported_control:
    raise RuntimeError(f'CCU chunk graph must use unrolled immediate conditions: {unsupported_control}')
print('CCU_GRAPH_ABI_PASS no_sub_imports=1 no_while_imports=1 no_var_compare_imports=1 (no CCU registration or NPU execution)')
library = ctypes.CDLL(sys.argv[1], mode=ctypes.RTLD_GLOBAL)
actual_payload = library.hep_payload_implementation()
if library.hep_device_protocol_version() != 3:
    raise RuntimeError('host/device kernel argument ABI mismatch')
if actual_payload != int(sys.argv[2] == 'vector'):
    raise RuntimeError('host/device payload build mismatch; check LD_LIBRARY_PATH')
print(f'PAYLOAD_BUILD_ABI_PASS impl={sys.argv[2]} (no NPU execution)')
for name in ('hep_transport', 'hep_transport_abi', 'hep_transport_configure', 'hep_create', 'hep_dispatch', 'hep_create_v2', 'hep_dispatch_v2',
             'hep_matrix_prepare', 'hep_matrix_run', 'hep_matrix_run_mode', 'hep_matrix_read',
             'hep_plan_timing', 'hep_stage_timing', 'hep_record_bytes', 'hep_combine', 'hep_synchronize', 'hep_close',
             'hep_set_direct_only', 'hep_set_local_tokens', 'hep_prepare_iteration', 'hep_execution_metrics', 'hep_configure', 'hep_execution_schedule', 'hep_execution_metrics_v2', 'hep_execution_metrics_v3', 'hep_mailbox_probe'):
    getattr(library, name)
print('ABI_CHECK PASS (no NPU execution)')
PY
echo "BUILD PASS ${output_dir}"
