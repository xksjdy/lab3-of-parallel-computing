#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstdint>
#include <exception>
#include <iomanip>
#include <iostream>
#include <iterator>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

struct Options {
    std::string mode = "nproc";
    std::size_t n = 1024;
    std::size_t p = 0;
    std::uint64_t seed = 1;
    bool print_header = true;
};

struct Stats {
    std::string mode;
    std::size_t n = 0;
    std::size_t p = 0;
    std::size_t block_size = 1;
    std::uint64_t stages = 0;
    std::uint64_t comparators = 0;
    std::uint64_t total_word_hops = 0;
    std::size_t max_stage_distance = 0;
    std::uint64_t max_stage_link_load = 0;
    bool sorted = false;
    double elapsed_ms = 0.0;
};

bool is_power_of_two(std::size_t x) {
    return x != 0 && (x & (x - 1)) == 0;
}

std::size_t parse_size(const std::string& value, const std::string& name) {
    std::size_t pos = 0;
    std::size_t parsed = 0;
    try {
        parsed = static_cast<std::size_t>(std::stoull(value, &pos));
    } catch (const std::exception&) {
        throw std::invalid_argument("invalid value for " + name + ": " + value);
    }
    if (pos != value.size()) {
        throw std::invalid_argument("invalid value for " + name + ": " + value);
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

        if (arg == "--mode") {
            opt.mode = require_value(arg);
        } else if (arg == "--n") {
            opt.n = parse_size(require_value(arg), arg);
        } else if (arg == "--p") {
            opt.p = parse_size(require_value(arg), arg);
        } else if (arg == "--seed") {
            opt.seed = static_cast<std::uint64_t>(parse_size(require_value(arg), arg));
        } else if (arg == "--no-header") {
            opt.print_header = false;
        } else if (arg == "--help" || arg == "-h") {
            std::cout
                << "Usage:\n"
                << "  bitonic_ring_sim --mode nproc --n 1024 [--seed 1]\n"
                << "  bitonic_ring_sim --mode pproc --n 1048576 --p 16 [--seed 1]\n"
                << "\n"
                << "Outputs CSV fields:\n"
                << "  mode,n,p,block_size,stages,comparators,total_word_hops,"
                << "max_stage_distance,max_stage_link_load,sorted,elapsed_ms\n";
            std::exit(0);
        } else {
            throw std::invalid_argument("unknown argument: " + arg);
        }
    }
    return opt;
}

std::vector<std::int64_t> make_values(std::size_t n, std::uint64_t seed) {
    std::vector<std::int64_t> values(n);
    std::mt19937_64 rng(seed);
    for (auto& value : values) {
        value = static_cast<std::int64_t>(rng());
    }
    return values;
}

std::size_t account_ring_exchange(
    std::size_t a,
    std::size_t b,
    std::size_t ring_size,
    std::uint64_t message_words,
    std::vector<std::uint64_t>& link_load) {
    const std::size_t clockwise = (b + ring_size - a) % ring_size;
    const std::size_t counter_clockwise = ring_size - clockwise;
    const bool use_clockwise = clockwise <= counter_clockwise;
    const std::size_t distance = use_clockwise ? clockwise : counter_clockwise;
    const std::uint64_t exchanged_words = 2ULL * message_words;

    std::size_t current = a;
    for (std::size_t step = 0; step < distance; ++step) {
        if (use_clockwise) {
            const std::size_t link = current;
            link_load[link] += exchanged_words;
            current = (current + 1) % ring_size;
        } else {
            const std::size_t link = (current + ring_size - 1) % ring_size;
            link_load[link] += exchanged_words;
            current = (current + ring_size - 1) % ring_size;
        }
    }

    return distance;
}

void finish_stage(Stats& stats, const std::vector<std::uint64_t>& link_load) {
    const auto stage_max = *std::max_element(link_load.begin(), link_load.end());
    stats.max_stage_link_load = std::max(stats.max_stage_link_load, stage_max);
}

Stats run_nproc(const Options& opt) {
    if (!is_power_of_two(opt.n) || opt.n < 2) {
        throw std::invalid_argument("nproc mode requires --n to be a power of two >= 2");
    }

    auto values = make_values(opt.n, opt.seed);
    Stats stats;
    stats.mode = "nproc";
    stats.n = opt.n;
    stats.p = opt.n;
    stats.block_size = 1;

    const auto start = std::chrono::steady_clock::now();

    for (std::size_t k = 2; k <= opt.n; k <<= 1) {
        for (std::size_t j = k >> 1; j > 0; j >>= 1) {
            ++stats.stages;
            std::vector<std::uint64_t> link_load(opt.n, 0);

            for (std::size_t i = 0; i < opt.n; ++i) {
                const std::size_t h = i ^ j;
                if (h <= i) {
                    continue;
                }

                const bool ascending = (i & k) == 0;
                const std::size_t distance =
                    account_ring_exchange(i, h, opt.n, 1, link_load);

                ++stats.comparators;
                stats.total_word_hops += 2ULL * static_cast<std::uint64_t>(distance);
                stats.max_stage_distance = std::max(stats.max_stage_distance, distance);

                if (ascending) {
                    if (values[i] > values[h]) {
                        std::swap(values[i], values[h]);
                    }
                } else {
                    if (values[i] < values[h]) {
                        std::swap(values[i], values[h]);
                    }
                }
            }

            finish_stage(stats, link_load);
        }
    }

    const auto stop = std::chrono::steady_clock::now();
    stats.elapsed_ms =
        std::chrono::duration<double, std::milli>(stop - start).count();
    stats.sorted = std::is_sorted(values.begin(), values.end());
    return stats;
}

void compare_split(
    std::vector<std::int64_t>& a,
    std::vector<std::int64_t>& b,
    bool a_keeps_lower) {
    const std::size_t m = a.size();
    std::vector<std::int64_t> merged;
    merged.reserve(2 * m);
    std::merge(a.begin(), a.end(), b.begin(), b.end(), std::back_inserter(merged));

    if (a_keeps_lower) {
        std::copy(merged.begin(), merged.begin() + static_cast<std::ptrdiff_t>(m), a.begin());
        std::copy(merged.begin() + static_cast<std::ptrdiff_t>(m), merged.end(), b.begin());
    } else {
        std::copy(merged.begin(), merged.begin() + static_cast<std::ptrdiff_t>(m), b.begin());
        std::copy(merged.begin() + static_cast<std::ptrdiff_t>(m), merged.end(), a.begin());
    }
}

bool blocks_are_sorted(const std::vector<std::vector<std::int64_t>>& blocks) {
    bool have_previous = false;
    std::int64_t previous = 0;
    for (const auto& block : blocks) {
        if (!std::is_sorted(block.begin(), block.end())) {
            return false;
        }
        for (const auto value : block) {
            if (have_previous && value < previous) {
                return false;
            }
            previous = value;
            have_previous = true;
        }
    }
    return true;
}

Stats run_pproc(const Options& opt) {
    if (!is_power_of_two(opt.n) || opt.n < 4) {
        throw std::invalid_argument("pproc mode requires --n to be a power of two >= 4");
    }
    if (!is_power_of_two(opt.p) || opt.p < 2 || opt.p >= opt.n) {
        throw std::invalid_argument("pproc mode requires --p to be a power of two and 2 <= p < n");
    }
    if (opt.n % opt.p != 0) {
        throw std::invalid_argument("pproc mode requires n to be divisible by p");
    }

    const std::size_t block_size = opt.n / opt.p;
    const auto values = make_values(opt.n, opt.seed);
    std::vector<std::vector<std::int64_t>> blocks(opt.p);
    for (std::size_t q = 0; q < opt.p; ++q) {
        blocks[q].assign(
            values.begin() + static_cast<std::ptrdiff_t>(q * block_size),
            values.begin() + static_cast<std::ptrdiff_t>((q + 1) * block_size));
    }

    Stats stats;
    stats.mode = "pproc";
    stats.n = opt.n;
    stats.p = opt.p;
    stats.block_size = block_size;

    const auto start = std::chrono::steady_clock::now();

    for (auto& block : blocks) {
        std::sort(block.begin(), block.end());
    }

    for (std::size_t k = 2; k <= opt.p; k <<= 1) {
        for (std::size_t j = k >> 1; j > 0; j >>= 1) {
            ++stats.stages;
            std::vector<std::uint64_t> link_load(opt.p, 0);

            for (std::size_t q = 0; q < opt.p; ++q) {
                const std::size_t h = q ^ j;
                if (h <= q) {
                    continue;
                }

                const bool ascending = (q & k) == 0;
                const std::size_t distance =
                    account_ring_exchange(q, h, opt.p, block_size, link_load);

                ++stats.comparators;
                stats.total_word_hops +=
                    2ULL * static_cast<std::uint64_t>(block_size) *
                    static_cast<std::uint64_t>(distance);
                stats.max_stage_distance = std::max(stats.max_stage_distance, distance);

                compare_split(blocks[q], blocks[h], ascending);
            }

            finish_stage(stats, link_load);
        }
    }

    const auto stop = std::chrono::steady_clock::now();
    stats.elapsed_ms =
        std::chrono::duration<double, std::milli>(stop - start).count();
    stats.sorted = blocks_are_sorted(blocks);
    return stats;
}

void print_stats(const Stats& stats, bool print_header) {
    if (print_header) {
        std::cout
            << "mode,n,p,block_size,stages,comparators,total_word_hops,"
            << "max_stage_distance,max_stage_link_load,sorted,elapsed_ms\n";
    }
    std::cout
        << stats.mode << ','
        << stats.n << ','
        << stats.p << ','
        << stats.block_size << ','
        << stats.stages << ','
        << stats.comparators << ','
        << stats.total_word_hops << ','
        << stats.max_stage_distance << ','
        << stats.max_stage_link_load << ','
        << (stats.sorted ? "true" : "false") << ','
        << std::fixed << std::setprecision(3) << stats.elapsed_ms << '\n';
}

}  // namespace

int main(int argc, char** argv) {
    try {
        const Options opt = parse_args(argc, argv);
        Stats stats;
        if (opt.mode == "nproc") {
            stats = run_nproc(opt);
        } else if (opt.mode == "pproc") {
            stats = run_pproc(opt);
        } else {
            throw std::invalid_argument("mode must be nproc or pproc");
        }
        print_stats(stats, opt.print_header);
        return stats.sorted ? 0 : 2;
    } catch (const std::exception& ex) {
        std::cerr << "error: " << ex.what() << '\n';
        return 1;
    }
}
