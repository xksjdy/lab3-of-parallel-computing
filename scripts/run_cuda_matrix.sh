#!/usr/bin/env bash
set -euo pipefail

graph_dir="${1:-../Lab2/data}"
out_dir="${2:-results/raw}"
repeat="${REPEAT:-3}"
sweep_repeat="${SWEEP_REPEAT:-1}"
max_iters="${MAX_ITERS:-100}"
l1_tol="${L1_TOL:-1e-4}"
verify="${VERIFY:-0}"
run_sweep="${RUN_SWEEP:-1}"
python_bin="${PYTHON:-python3}"

default_low="${DEFAULT_SPLIT_LOW:-32}"
default_high="${DEFAULT_SPLIT_HIGH:-256}"
tuned_low="${TUNED_SPLIT_LOW:-${default_low}}"
tuned_high="${TUNED_SPLIT_HIGH:-${default_high}}"

mkdir -p "${out_dir}"

timestamp="$(date +%Y%m%d_%H%M%S)"
sweep_file="${out_dir}/cuda_split_sweep_${timestamp}.csv"
out_file="${out_dir}/cuda_matrix_${timestamp}.csv"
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

representative_graphs=(
    "web-Google.mtx"
    "soc-LiveJournal1.mtx"
)

split_lows=(8 16 32 64)
split_highs=(128 256 512 1024)

verify_args=()
if [[ "${verify}" != "0" ]]; then
    verify_args=(--verify --l1-tol "${l1_tol}")
fi

header="$("${bench}" --header)"

run_one() {
    local variant="$1"
    local graph="$2"
    local impl="$3"
    local reorder="$4"
    local split_low="$5"
    local split_high="$6"
    local runs="$7"
    local dest="$8"
    local path="${graph_dir}/${graph}"

    if [[ ! -f "${path}" ]]; then
        echo "skip missing graph: ${path}" >&2
        return
    fi

    echo "run variant=${variant} graph=${graph} impl=${impl} reorder=${reorder} split=${split_low}/${split_high}" >&2
    printf '%s,' "${variant}" >> "${dest}"
    "${bench}" \
        --graph "${path}" \
        --impl "${impl}" \
        --reorder "${reorder}" \
        --split-low "${split_low}" \
        --split-high "${split_high}" \
        --max-iters "${max_iters}" \
        --repeat "${runs}" \
        "${verify_args[@]}" \
        --no-header >> "${dest}"
}

if [[ "${run_sweep}" != "0" ]]; then
    printf 'variant,%s\n' "${header}" > "${sweep_file}"
    for graph in "${representative_graphs[@]}"; do
        for low in "${split_lows[@]}"; do
            for high in "${split_highs[@]}"; do
                if (( low >= high )); then
                    continue
                fi
                run_one "sweep_${low}_${high}" "${graph}" "cuda_split3" "none" \
                    "${low}" "${high}" "${sweep_repeat}" "${sweep_file}"
            done
        done
    done

    read -r tuned_low tuned_high tuned_geo tuned_soc < <(
        "${python_bin}" scripts/select_tuned_split.py \
            --sweep "${sweep_file}" \
            --default-low "${default_low}" \
            --default-high "${default_high}"
    )
    echo "selected tuned split=${tuned_low}/${tuned_high} geo_speedup=${tuned_geo} soc_speedup=${tuned_soc}" >&2
else
    echo "skip sweep; using tuned split=${tuned_low}/${tuned_high}" >&2
fi

printf 'variant,%s\n' "${header}" > "${out_file}"

for graph in "${graphs[@]}"; do
    run_one "cuda_naive" "${graph}" "cuda_naive" "none" \
        "${default_low}" "${default_high}" "${repeat}" "${out_file}"
    run_one "split3_default" "${graph}" "cuda_split3" "none" \
        "${default_low}" "${default_high}" "${repeat}" "${out_file}"
    run_one "split3_tuned" "${graph}" "cuda_split3" "none" \
        "${tuned_low}" "${tuned_high}" "${repeat}" "${out_file}"
    run_one "split3_tuned_incoming_src_asc" "${graph}" "cuda_split3" "incoming_src_asc" \
        "${tuned_low}" "${tuned_high}" "${repeat}" "${out_file}"
    run_one "split3_tuned_indegree_desc" "${graph}" "cuda_split3" "indegree_desc" \
        "${tuned_low}" "${tuned_high}" "${repeat}" "${out_file}"
    run_one "split3_tuned_indegree_desc_incoming_src_asc" "${graph}" "cuda_split3" "indegree_desc_incoming_src_asc" \
        "${tuned_low}" "${tuned_high}" "${repeat}" "${out_file}"
done

echo "${out_file}"
