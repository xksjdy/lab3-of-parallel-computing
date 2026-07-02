#pragma once

#include "graph_io.hpp"

#include <vector>

struct PageRankParams {
    float alpha = 0.85f;
    float eps = 1.0e-6f;
    int max_iters = 100;
};

struct PageRankResult {
    int iterations = 0;
    double total_ms = 0.0;
    double per_iter_ms = 0.0;
};

struct RankStats {
    double sum = 0.0;
    float min_rank = 0.0f;
};

PageRankResult pagerank_serial(
    const Graph& graph,
    const PageRankParams& params,
    std::vector<float>* rank_out = nullptr);

PageRankResult pagerank_openmp_guided(
    const Graph& graph,
    const PageRankParams& params,
    int threads,
    std::vector<float>* rank_out = nullptr);

RankStats compute_rank_stats(const std::vector<float>& ranks);
double l1_error(const std::vector<float>& lhs, const std::vector<float>& rhs);
