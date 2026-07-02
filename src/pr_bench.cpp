#include "graph_io.hpp"
#include "pagerank_cpu.hpp"
#include "pagerank_cuda.hpp"

#include <cmath>
#include <cstdlib>
#include <exception>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

#ifdef _WIN32
constexpr const char* kPlatform = "windows_cuda";
#else
constexpr const char* kPlatform = "linux_cuda";
#endif

struct Options {
    std::string graph_path;
    std::string impl = "cuda_naive";
    std::string reorder = "none";
    int repeat = 3;
    bool verify = false;
    bool header_only = false;
    bool print_header = true;
    double l1_tol = 1.0e-4;
    PageRankParams params;
    CudaPageRankConfig cuda_config;
};

void print_usage(std::ostream& os, const char* program) {
    os
        << "Usage:\n"
        << "  " << program << " --graph <path.mtx> [--impl cuda_naive|cuda_split3]\n"
        << "      [--reorder none|indegree_desc|incoming_src_asc|indegree_desc_incoming_src_asc]\n"
        << "      [--split-low 32] [--split-high 256]\n"
        << "      [--alpha 0.85] [--eps 1e-6] [--max-iters 100]\n"
        << "      [--repeat 3] [--verify] [--l1-tol 1e-4]\n"
        << "      [--header] [--no-header]\n";
}

int parse_int(const std::string& value, const std::string& name) {
    std::size_t pos = 0;
    int parsed = 0;
    try {
        parsed = std::stoi(value, &pos);
    } catch (const std::exception&) {
        throw std::invalid_argument("invalid integer for " + name + ": " + value);
    }
    if (pos != value.size()) {
        throw std::invalid_argument("invalid integer for " + name + ": " + value);
    }
    return parsed;
}

float parse_float(const std::string& value, const std::string& name) {
    std::size_t pos = 0;
    float parsed = 0.0f;
    try {
        parsed = std::stof(value, &pos);
    } catch (const std::exception&) {
        throw std::invalid_argument("invalid float for " + name + ": " + value);
    }
    if (pos != value.size()) {
        throw std::invalid_argument("invalid float for " + name + ": " + value);
    }
    return parsed;
}

Options parse_args(int argc, char** argv) {
    Options opt;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        auto require_value = [&](const std::string& name) -> std::string {
            if (i + 1 >= argc) {
                throw std::invalid_argument("missing value after " + name);
            }
            return argv[++i];
        };

        if (arg == "--graph") {
            opt.graph_path = require_value(arg);
        } else if (arg == "--impl") {
            opt.impl = require_value(arg);
        } else if (arg == "--reorder") {
            opt.reorder = require_value(arg);
        } else if (arg == "--split-low") {
            opt.cuda_config.split_low = parse_int(require_value(arg), arg);
        } else if (arg == "--split-high") {
            opt.cuda_config.split_high = parse_int(require_value(arg), arg);
        } else if (arg == "--alpha") {
            opt.params.alpha = parse_float(require_value(arg), arg);
        } else if (arg == "--eps") {
            opt.params.eps = parse_float(require_value(arg), arg);
        } else if (arg == "--max-iters" || arg == "--max-iter") {
            opt.params.max_iters = parse_int(require_value(arg), arg);
        } else if (arg == "--repeat" || arg == "--runs") {
            opt.repeat = parse_int(require_value(arg), arg);
        } else if (arg == "--verify") {
            opt.verify = true;
        } else if (arg == "--l1-tol") {
            opt.l1_tol = static_cast<double>(parse_float(require_value(arg), arg));
        } else if (arg == "--header") {
            opt.header_only = true;
        } else if (arg == "--no-header") {
            opt.print_header = false;
        } else if (arg == "--help" || arg == "-h") {
            print_usage(std::cout, argv[0]);
            std::exit(0);
        } else {
            throw std::invalid_argument("unknown argument: " + arg);
        }
    }

    if (opt.graph_path.empty() && !opt.header_only) {
        throw std::invalid_argument("--graph is required");
    }
    if (opt.impl != "cuda_naive" && opt.impl != "cuda_split3") {
        throw std::invalid_argument("--impl must be cuda_naive or cuda_split3");
    }
    if (opt.reorder != "none" &&
        opt.reorder != "indegree_desc" &&
        opt.reorder != "incoming_src_asc" &&
        opt.reorder != "indegree_desc_incoming_src_asc") {
        throw std::invalid_argument(
            "--reorder must be none, indegree_desc, incoming_src_asc, or indegree_desc_incoming_src_asc");
    }
    if (opt.cuda_config.split_low <= 0) {
        throw std::invalid_argument("--split-low must be positive");
    }
    if (opt.cuda_config.split_high <= opt.cuda_config.split_low) {
        throw std::invalid_argument("--split-high must be greater than --split-low");
    }
    if (opt.params.max_iters <= 0) {
        throw std::invalid_argument("--max-iters must be positive");
    }
    if (opt.repeat <= 0) {
        throw std::invalid_argument("--repeat must be positive");
    }
    if (opt.l1_tol <= 0.0) {
        throw std::invalid_argument("--l1-tol must be positive");
    }

    return opt;
}

void print_header() {
    std::cout
        << "platform,impl_label,reorder,split_low,split_high,graph,n,nnz,alpha,eps,iterations,total_ms,"
        << "per_iter_ms,mteps,ns_per_edge,h2d_ms,d2h_ms,update_ms,"
        << "dangling_reduce_ms,residual_reduce_ms,rank_sum,min_rank,"
        << "l1_error_vs_serial,n_dangling,n_low,n_mid,n_high,e_low,e_mid,e_high,device\n";
}

}  // namespace

int main(int argc, char** argv) {
    try {
        const Options opt = parse_args(argc, argv);
        if (opt.header_only && opt.graph_path.empty()) {
            print_header();
            return 0;
        }

        std::cerr << "Loading " << opt.graph_path << " ...\n";
        Graph graph = load_mtx(opt.graph_path);
        std::cerr << "  n=" << graph.n << " nnz=" << graph.nnz << '\n';
        if (opt.reorder == "indegree_desc" ||
            opt.reorder == "indegree_desc_incoming_src_asc") {
            std::cerr << "Applying indegree-desc vertex reorder ...\n";
            graph = reorder_by_indegree_desc(graph);
        }
        if (opt.reorder == "incoming_src_asc" ||
            opt.reorder == "indegree_desc_incoming_src_asc") {
            std::cerr << "Sorting incoming source ids within each CSC column ...\n";
            graph = sort_incoming_sources_asc(graph);
        }

        CudaPageRankResult best;
        std::vector<float> best_rank;
        double best_per_iter = std::numeric_limits<double>::infinity();

        for (int run = 0; run < opt.repeat; ++run) {
            std::vector<float> ranks;
            const CudaPageRankResult result = opt.impl == "cuda_split3"
                ? pagerank_cuda_split3(graph, opt.params, opt.cuda_config, &ranks)
                : pagerank_cuda_naive(graph, opt.params, opt.cuda_config, &ranks);

            std::cerr
                << "  run " << (run + 1) << '/' << opt.repeat << ": "
                << result.iterations << " iters, "
                << std::fixed << std::setprecision(3) << result.total_ms
                << " ms kernel+reduction, "
                << result.per_iter_ms << " ms/iter on "
                << result.device_name << " sm_"
                << result.device_major << result.device_minor << '\n';

            if (result.per_iter_ms < best_per_iter) {
                best_per_iter = result.per_iter_ms;
                best = result;
                best_rank = std::move(ranks);
            }
        }

        const RankStats rank_stats = compute_rank_stats(best_rank);
        if (opt.verify) {
            if (rank_stats.min_rank < -1.0e-7f) {
                throw std::runtime_error("verification failed: negative rank detected");
            }
            if (std::fabs(rank_stats.sum - 1.0) > 1.0e-3) {
                throw std::runtime_error("verification failed: rank sum is not close to 1");
            }
        }

        double error_vs_serial = 0.0;
        if (opt.verify) {
            std::vector<float> serial_rank;
            pagerank_serial(graph, opt.params, &serial_rank);
            error_vs_serial = l1_error(best_rank, serial_rank);
            std::cerr
                << "  L1 error vs serial: "
                << std::scientific << std::setprecision(6) << error_vs_serial << '\n';
            if (error_vs_serial > opt.l1_tol) {
                throw std::runtime_error("verification failed: L1 error exceeds tolerance");
            }
        }

        const double mteps =
            static_cast<double>(graph.nnz) / (best.per_iter_ms * 1000.0);
        const double ns_per_edge =
            best.per_iter_ms * 1.0e6 / static_cast<double>(graph.nnz);

        if (opt.print_header) {
            print_header();
        }

        std::cout
            << kPlatform << ','
            << opt.impl << ','
            << opt.reorder << ','
            << best.split_low << ','
            << best.split_high << ','
            << graph.name << ','
            << graph.n << ','
            << graph.nnz << ','
            << std::fixed << std::setprecision(6) << opt.params.alpha << ','
            << std::scientific << std::setprecision(2) << opt.params.eps << ','
            << best.iterations << ','
            << std::fixed << std::setprecision(4) << best.total_ms << ','
            << std::fixed << std::setprecision(4) << best.per_iter_ms << ','
            << std::fixed << std::setprecision(4) << mteps << ','
            << std::fixed << std::setprecision(4) << ns_per_edge << ','
            << std::fixed << std::setprecision(4) << best.h2d_ms << ','
            << std::fixed << std::setprecision(4) << best.d2h_ms << ','
            << std::fixed << std::setprecision(4) << best.update_ms << ','
            << std::fixed << std::setprecision(4) << best.dangling_reduce_ms << ','
            << std::fixed << std::setprecision(4) << best.residual_reduce_ms << ','
            << std::fixed << std::setprecision(8) << rank_stats.sum << ','
            << std::scientific << std::setprecision(6) << rank_stats.min_rank << ','
            << std::scientific << std::setprecision(6) << error_vs_serial << ','
            << best.n_dangling << ','
            << best.n_low << ','
            << best.n_mid << ','
            << best.n_high << ','
            << best.e_low << ','
            << best.e_mid << ','
            << best.e_high << ','
            << '"' << best.device_name << " sm_"
            << best.device_major << best.device_minor << '"' << '\n';

        return 0;
    } catch (const std::exception& ex) {
        std::cerr << "error: " << ex.what() << '\n';
        print_usage(std::cerr, argc > 0 ? argv[0] : "pr_bench");
        return 1;
    }
}
