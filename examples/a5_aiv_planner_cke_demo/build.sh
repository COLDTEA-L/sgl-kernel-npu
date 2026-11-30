#!/usr/bin/env bash
set -euo pipefail
demo_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
cann_root=${ASCEND_HOME_PATH:-/usr/local/Ascend/cann}
build_dir=${BUILD_DIR:-"${demo_dir}/build"}
test -f "${cann_root}/include/hcomm/ccu/ccu_res.h" || { echo 'Missing CANN public CCU headers' >&2; exit 1; }
mkdir -p "${build_dir}"
cann_root=$(readlink -f "${cann_root}")
compiler="${cann_root}/bin/bisheng"
test -x "${compiler}"
export LD_LIBRARY_PATH="${cann_root}/lib64:${LD_LIBRARY_PATH:-}"
common=(-I"${cann_root}/include" -I"${demo_dir}")
echo "CANN_ROOT=${cann_root}"
"${compiler}" --version
"${compiler}" -xcce --cce-aicore-arch=dav-c310-vec -std=c++17 -O2 -fPIC \
  -DREGISTER_BASE -DNPU_ARCH=3510 "${common[@]}" \
  -I"${cann_root}/pkg_inc" -I"${cann_root}/pkg_inc/runtime" \
  -I"${cann_root}/pkg_inc/runtime/runtime" \
  -mllvm -cce-aicore-dcci-insert-for-scalar=false \
  -c "${demo_dir}/planner.cpp" -o "${build_dir}/planner.o"
"${compiler}" -shared --cce-fatobj-link "${build_dir}/planner.o" \
  -L"${cann_root}/lib64" -lruntime -lascendcl \
  -o "${build_dir}/libaiv_cke_planner.so"
g++ -std=c++17 -O2 -Wall -Wextra -Werror "${common[@]}" \
  -isystem "${cann_root}/include/hccl" -isystem "${cann_root}/include/hcomm" \
  -isystem "${cann_root}/include/hcomm/ccu" -isystem "${cann_root}/pkg_inc/hcomm/ccu" \
  "${demo_dir}/main.cc" -L"${build_dir}" -laiv_cke_planner \
  -L"${cann_root}/lib64" -lhcomm -lhccl -lascendcl -lruntime -lc_sec -ldl -pthread \
  -Wl,-rpath,'$ORIGIN' -Wl,-rpath,"${cann_root}/lib64" \
  -o "${build_dir}/aiv_cke_demo"
"${build_dir}/aiv_cke_demo" --check-runtime
echo "BUILD PASS: ${build_dir}/aiv_cke_demo (hardware execution not performed)"
