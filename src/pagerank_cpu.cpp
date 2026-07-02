#include "pagerank_cpu.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <stdexcept>

#ifdef LAB3_HAS_OPENMP
#include <omp.h>
#endif

namespace {

using Clock = std::chrono::steady_clock;

std::vector<float> make_initial_rank(int n) {
    if (n <= 0) {
        throw std::invalid_argument("graph must contain at least one vertex");
    }
    return std::vector<float>(static_cast<std::size_t>(n), 1.0f / static_cast<float>(n));
}

}  // namespace

PageRankResult pagerank_serial(
    const Graph& graph,
    const PageRankParams& params,
    std::vector<float>* rank_out) {
    const int n = graph.n;
    const int* col_ptr = graph.col_ptr.data();
    const int* row_idx = graph.row_idx.data();
    const float* inv_out = graph.inv_out.data();

    std::vector<float> rank = make_initial_rank(n);
    std::vector<float> next(static_cast<std::size_t>(n), 0.0f);

    const auto start = Clock::now();
    int final_iter = 0;

    for (int iter = 0; iter < params.max_iters; ++iter) {
        float dangling = 0.0f;
        for (int v = 0; v < n; ++v) {
            if (inv_out[v] == 0.0f) {
                dangling += rank[static_cast<std::size_t>(v)];
            }
        }

        const float base =
            (1.0f - params.alpha) / static_cast<float>(n) +
            params.alpha * dangling / static_cast<float>(n);

        float delta = 0.0f;
        for (int v = 0; v < n; ++v) {
            float incoming = 0.0f;
            for (int e = col_ptr[v]; e < col_ptr[v + 1]; ++e) {
                const int u = row_idx[e];
                incoming += rank[static_cast<std::size_t>(u)] * inv_out[u];
            }

            const float new_rank = base + params.alpha * incoming;
            next[static_cast<std::size_t>(v)] = new_rank;
            delta += std::fabs(new_rank - rank[static_cast<std::size_t>(v)]);
        }

        rank.swap(next);
        final_iter = iter + 1;
        if (delta < params.eps) {
            break;
        }
    }

    const auto stop = Clock::now();
    const double total_ms = std::chrono::duration<double, std::milli>(stop - start).count();

    if (rank_out != nullptr) {
        *rank_out = std::move(rank);
    }

    return PageRankResult{
        final_iter,
        total_ms,
        final_iter > 0 ? total_ms / static_cast<double>(final_iter) : 0.0,
    };
}

PageRankResult pagerank_openmp_guided(
    const Graph& graph,
    const PageRankParams& params,
    int threads,
    std::vector<float>* rank_out) {
#ifndef LAB3_HAS_OPENMP
    (void)graph;
    (void)params;
    (void)threads;
    (void)rank_out;
    throw std::runtime_error("pr_cpu_bench was built without OpenMP support");
#else
    if (threads <= 0) {
        threads = omp_get_max_threads();
    }

    const int n = graph.n;
    const int* col_ptr = graph.col_ptr.data();
    const int* row_idx = graph.row_idx.data();
    const float* inv_out = graph.inv_out.data();

    std::vector<float> rank_storage = make_initial_rank(n);
    std::vector<float> next_storage(static_cast<std::size_t>(n), 0.0f);
    float* rank = rank_storage.data();
    float* next = next_storage.data();

    int final_iter = 0;
    bool converged = false;
    float dangling = 0.0f;
    float delta = 0.0f;
    float base = 0.0f;

    const auto start = Clock::now();

#pragma omp parallel num_threads(threads)
    {
        for (int iter = 0; iter < params.max_iters; ++iter) {
            if (converged) {
                break;
            }

#pragma omp for schedule(guided) reduction(+ : dangling)
            for (int v = 0; v < n; ++v) {
                if (inv_out[v] == 0.0f) {
                    dangling += rank[v];
                }
            }

#pragma omp single
            {
                base =
                    (1.0f - params.alpha) / static_cast<float>(n) +
                    params.alpha * dangling / static_cast<float>(n);
            }

#pragma omp for schedule(guided) reduction(+ : delta)
            for (int v = 0; v < n; ++v) {
                float incoming = 0.0f;
                for (int e = col_ptr[v]; e < col_ptr[v + 1]; ++e) {
                    const int u = row_idx[e];
                    incoming += rank[u] * inv_out[u];
                }

                const float new_rank = base + params.alpha * incoming;
                next[v] = new_rank;
                delta += std::fabs(new_rank - rank[v]);
            }

#pragma omp single
            {
                std::swap(rank, next);
                final_iter = iter + 1;
                if (delta < params.eps) {
                    converged = true;
                }
                dangling = 0.0f;
                delta = 0.0f;
            }
        }
    }

    const auto stop = Clock::now();
    const double total_ms = std::chrono::duration<double, std::milli>(stop - start).count();

    if (rank_out != nullptr) {
        const float* final_rank = rank;
        rank_out->assign(final_rank, final_rank + n);
    }

    return PageRankResult{
        final_iter,
        total_ms,
        final_iter > 0 ? total_ms / static_cast<double>(final_iter) : 0.0,
    };
#endif
}

RankStats compute_rank_stats(const std::vector<float>& ranks) {
    RankStats stats;
    stats.min_rank = std::numeric_limits<float>::infinity();

    for (const float rank : ranks) {
        stats.sum += static_cast<double>(rank);
        stats.min_rank = std::min(stats.min_rank, rank);
    }

    if (ranks.empty()) {
        stats.min_rank = 0.0f;
    }

    return stats;
}

double l1_error(const std::vector<float>& lhs, const std::vector<float>& rhs) {
    if (lhs.size() != rhs.size()) {
        throw std::invalid_argument("rank vectors must have the same length");
    }

    double error = 0.0;
    for (std::size_t i = 0; i < lhs.size(); ++i) {
        error += std::fabs(static_cast<double>(lhs[i]) - static_cast<double>(rhs[i]));
    }
    return error;
}
