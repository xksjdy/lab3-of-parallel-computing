#!/usr/bin/env bash
set -euo pipefail

graph_dir="${1:-../Lab2/data}"
out_dir="${2:-results/raw}"
repeat="${REPEAT:-3}"
max_iters="${MAX_ITERS:-100}"
l1_tol="${L1_TOL:-1e-4}"

mkdir -p "${out_dir}"

timestamp="$(date +%Y%m%d_%H%M%S)"
out_file="${out_dir}/cuda_naive_${timestamp}.csv"
bench="./build-cuda/pr_bench"

if [[ ! -x "${bench}" ]]; then
    echo "missing ${bench}; run: CUDACXX=/usr/local/cuda-12.8/bin/nvcc cmake -S . -B build-cuda -DCMAKE_BUILD_TYPE=Release && cmake --build build-cuda --target pr_bench -j" >&2
    exit 1
fi

graphs=(
    "kronecker_16.mtx"
    "kronecker_20.mtx"
    "web-Google.mtx"
    "soc-LiveJournal1.mtx"
)

"${bench}" --header > "${out_file}"

for graph in "${graphs[@]}"; do
    path="${graph_dir}/${graph}"
    if [[ ! -f "${path}" ]]; then
        echo "skip missing graph: ${path}" >&2
        continue
    fi

    "${bench}" --graph "${path}" --impl cuda_naive \
        --max-iters "${max_iters}" --repeat "${repeat}" \
        --verify --l1-tol "${l1_tol}" --no-header >> "${out_file}"
done

echo "${out_file}"
