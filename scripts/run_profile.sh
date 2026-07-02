#!/usr/bin/env bash
set -euo pipefail

graph_dir="${1:-../Lab2/data}"
raw_dir="${2:-results/raw}"
summary_file="${3:-results/nsight_profile_attempts.csv}"
max_iters="${PROFILE_MAX_ITERS:-5}"
profile_set="${PROFILE_SET:-basic}"
tuned_low="${TUNED_SPLIT_LOW:-32}"
tuned_high="${TUNED_SPLIT_HIGH:-256}"
ncu_bin="${NCU_BIN:-/usr/local/cuda-12.8/bin/ncu}"
bench="./build-cuda/pr_bench"

mkdir -p "${raw_dir}"
mkdir -p "$(dirname "${summary_file}")"

if [[ ! -x "${bench}" ]]; then
    echo "missing ${bench}; build pr_bench first" >&2
    exit 1
fi

if [[ ! -x "${ncu_bin}" ]]; then
    echo "missing Nsight Compute CLI: ${ncu_bin}" >&2
    exit 1
fi

timestamp="$(date +%Y%m%d_%H%M%S)"

printf 'graph,variant,impl,reorder,split_low,split_high,profile_set,kernel_filter,launch_skip_before_match,launch_count,max_iters,ncu_status,exit_code,log_file\n' > "${summary_file}"

configs=(
    "web-Google.mtx cuda_naive cuda_naive none 32 256 regex:pagerank_naive_kernel 1"
    "web-Google.mtx split3_default cuda_split3 none 32 256 regex:pagerank_.*_kernel 3"
    "web-Google.mtx split3_tuned cuda_split3 none ${tuned_low} ${tuned_high} regex:pagerank_.*_kernel 3"
    "soc-LiveJournal1.mtx cuda_naive cuda_naive none 32 256 regex:pagerank_naive_kernel 1"
    "soc-LiveJournal1.mtx split3_default cuda_split3 none 32 256 regex:pagerank_.*_kernel 3"
    "soc-LiveJournal1.mtx split3_tuned cuda_split3 none ${tuned_low} ${tuned_high} regex:pagerank_.*_kernel 3"
)

for config in "${configs[@]}"; do
    read -r graph variant impl reorder split_low split_high kernel_filter launch_count <<< "${config}"
    path="${graph_dir}/${graph}"
    if [[ ! -f "${path}" ]]; then
        echo "skip missing graph: ${path}" >&2
        continue
    fi

    graph_name="${graph%.mtx}"
    log_file="${raw_dir}/ncu_${profile_set}_${graph_name}_${variant}_${impl}_${reorder}_${split_low}_${split_high}_${timestamp}.txt"
    echo "profile set=${profile_set} graph=${graph_name} variant=${variant} impl=${impl} reorder=${reorder} split=${split_low}/${split_high}" >&2

    set +e
    "${ncu_bin}" \
        --set "${profile_set}" \
        --target-processes all \
        --kernel-name "${kernel_filter}" \
        --launch-skip-before-match 2 \
        --launch-count "${launch_count}" \
        --csv \
        "${bench}" \
        --graph "${path}" \
        --impl "${impl}" \
        --reorder "${reorder}" \
        --split-low "${split_low}" \
        --split-high "${split_high}" \
        --max-iters "${max_iters}" \
        --repeat 1 \
        --no-header > "${log_file}" 2>&1
    exit_code=$?
    set -e

    ncu_status="ok"
    if grep -q "ERR_NVGPUCTRPERM" "${log_file}"; then
        ncu_status="permission_denied"
    elif grep -q "No metrics to collect" "${log_file}"; then
        ncu_status="no_metrics"
    elif [[ "${exit_code}" -ne 0 ]]; then
        ncu_status="failed"
    fi

    printf '%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s\n' \
        "${graph_name}" "${variant}" "${impl}" "${reorder}" \
        "${split_low}" "${split_high}" "${profile_set}" "${kernel_filter}" \
        "2" "${launch_count}" "${max_iters}" "${ncu_status}" "${exit_code}" "${log_file}" \
        >> "${summary_file}"
done

echo "${summary_file}"
