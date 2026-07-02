#include "graph_io.hpp"
#include "pagerank_cpu.hpp"

#include <cstdlib>
#include <cmath>
#include <exception>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

#ifdef _WIN32
constexpr const char* kPlatform = "windows";
#else
constexpr const char* kPlatform = "linux";
#endif

struct Options {
    std::string graph_path;
    std::string impl = "cpu_serial";
    int threads = 16;
    int repeat = 3;
    bool verify = false;
    bool header_only = false;
    bool print_header = true;
    double l1_tol = 1.0e-4;
    PageRankParams params;
};

void print_usage(std::ostream& os, const char* program) {
    os
        << "Usage:\n"
        << "  " << program << " --graph <path.mtx> [--impl cpu_serial|openmp_guided]\n"
        << "      [--threads 16] [--alpha 0.85] [--eps 1e-6]\n"
        << "      [--max-iters 100] [--repeat 3] [--verify] [--l1-tol 1e-4]\n"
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
        } else if (arg == "--threads") {
            opt.threads = parse_int(require_value(arg), arg);
        } else if (arg == "--alpha") {
            opt.params.alpha = parse_float(require_value(arg), arg);
        } else if (arg == "--eps") {
            opt.params.eps = parse_float(require_value(arg), arg);
        } else if (arg == "--l1-tol") {
            opt.l1_tol = static_cast<double>(parse_float(require_value(arg), arg));
        } else if (arg == "--max-iters" || arg == "--max-iter") {
            opt.params.max_iters = parse_int(require_value(arg), arg);
        } else if (arg == "--repeat" || arg == "--runs") {
            opt.repeat = parse_int(require_value(arg), arg);
        } else if (arg == "--verify") {
            opt.verify = true;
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
    if (opt.impl != "cpu_serial" && opt.impl != "openmp_guided") {
        throw std::invalid_argument("--impl must be cpu_serial or openmp_guided");
    }
    if (opt.threads <= 0) {
        throw std::invalid_argument("--threads must be positive");
    }
    if (opt.repeat <= 0) {
        throw std::invalid_argument("--repeat must be positive");
    }
    if (opt.params.max_iters <= 0) {
        throw std::invalid_argument("--max-iters must be positive");
    }
    if (opt.l1_tol <= 0.0) {
        throw std::invalid_argument("--l1-tol must be positive");
    }

    return opt;
}

PageRankResult run_once(
    const Graph& graph,
    const Options& opt,
    std::vector<float>* ranks) {
    if (opt.impl == "cpu_serial") {
        return pagerank_serial(graph, opt.params, ranks);
    }
    return pagerank_openmp_guided(graph, opt.params, opt.threads, ranks);
}

void print_header() {
    std::cout
        << "platform,impl_label,graph,n,nnz,alpha,eps,threads,schedule,"
        << "iterations,total_ms,per_iter_ms,mteps,ns_per_edge,rank_sum,"
        << "min_rank,l1_error_vs_serial\n";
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
        const Graph graph = load_mtx(opt.graph_path);
        std::cerr << "  n=" << graph.n << " nnz=" << graph.nnz << '\n';

        PageRankResult best;
        std::vector<float> best_rank;
        double best_ms = std::numeric_limits<double>::infinity();

        for (int run = 0; run < opt.repeat; ++run) {
            std::vector<float> ranks;
            const PageRankResult result = run_once(graph, opt, &ranks);
            std::cerr
                << "  run " << (run + 1) << '/' << opt.repeat << ": "
                << result.iterations << " iters, "
                << std::fixed << std::setprecision(3) << result.total_ms << " ms\n";

            if (result.total_ms < best_ms) {
                best_ms = result.total_ms;
                best = result;
                best_rank = std::move(ranks);
            }
        }

        double error_vs_serial = 0.0;
        if (opt.verify || opt.impl == "openmp_guided") {
            std::vector<float> serial_rank;
            pagerank_serial(graph, opt.params, &serial_rank);
            error_vs_serial = l1_error(best_rank, serial_rank);
            std::cerr
                << "  L1 error vs serial: "
                << std::scientific << std::setprecision(6) << error_vs_serial << '\n';

            if (opt.verify && error_vs_serial > opt.l1_tol) {
                throw std::runtime_error("verification failed: L1 error exceeds tolerance");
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

        const double mteps =
            static_cast<double>(graph.nnz) / (best.per_iter_ms * 1000.0);
        const double ns_per_edge =
            best.per_iter_ms * 1.0e6 / static_cast<double>(graph.nnz);
        const int reported_threads = opt.impl == "cpu_serial" ? 1 : opt.threads;
        const char* schedule = opt.impl == "cpu_serial" ? "none" : "guided";

        if (opt.print_header) {
            print_header();
        }

        std::cout
            << kPlatform << ','
            << opt.impl << ','
            << graph.name << ','
            << graph.n << ','
            << graph.nnz << ','
            << std::fixed << std::setprecision(6) << opt.params.alpha << ','
            << std::scientific << std::setprecision(2) << opt.params.eps << ','
            << reported_threads << ','
            << schedule << ','
            << best.iterations << ','
            << std::fixed << std::setprecision(4) << best.total_ms << ','
            << std::fixed << std::setprecision(4) << best.per_iter_ms << ','
            << std::fixed << std::setprecision(4) << mteps << ','
            << std::fixed << std::setprecision(4) << ns_per_edge << ','
            << std::fixed << std::setprecision(8) << rank_stats.sum << ','
            << std::scientific << std::setprecision(6) << rank_stats.min_rank << ','
            << std::scientific << std::setprecision(6) << error_vs_serial << '\n';

        return 0;
    } catch (const std::exception& ex) {
        std::cerr << "error: " << ex.what() << '\n';
        print_usage(std::cerr, argc > 0 ? argv[0] : "pr_cpu_bench");
        return 1;
    }
}
