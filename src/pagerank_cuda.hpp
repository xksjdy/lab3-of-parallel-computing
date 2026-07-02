#pragma once

#include "graph_io.hpp"
#include "pagerank_cpu.hpp"

#include <cstdint>
#include <string>
#include <vector>

struct CudaPageRankConfig {
    int split_low = 32;
    int split_high = 256;
};

struct CudaPageRankResult {
    int iterations = 0;
    double total_ms = 0.0;
    double per_iter_ms = 0.0;
    double h2d_ms = 0.0;
    double d2h_ms = 0.0;
    double update_ms = 0.0;
    double dangling_reduce_ms = 0.0;
    double residual_reduce_ms = 0.0;
    int split_low = 32;
    int split_high = 256;
    int n_dangling = 0;
    int n_low = 0;
    int n_mid = 0;
    int n_high = 0;
    std::int64_t e_low = 0;
    std::int64_t e_mid = 0;
    std::int64_t e_high = 0;
    std::string device_name;
    int device_major = 0;
    int device_minor = 0;
};

CudaPageRankResult pagerank_cuda_naive(
    const Graph& graph,
    const PageRankParams& params,
    const CudaPageRankConfig& config,
    std::vector<float>* rank_out);

CudaPageRankResult pagerank_cuda_split3(
    const Graph& graph,
    const PageRankParams& params,
    const CudaPageRankConfig& config,
    std::vector<float>* rank_out);
