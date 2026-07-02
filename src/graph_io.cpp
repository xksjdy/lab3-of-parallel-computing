#include "graph_io.hpp"

#include <algorithm>
#include <cstdio>
#include <numeric>
#include <stdexcept>

namespace {

void populate_dangling_vertices(Graph& graph) {
    graph.dangling_vertices.clear();
    graph.dangling_vertices.reserve(static_cast<std::size_t>(graph.n / 8));
    for (int v = 0; v < graph.n; ++v) {
        if (graph.inv_out[static_cast<std::size_t>(v)] == 0.0f) {
            graph.dangling_vertices.push_back(v);
        }
    }
}

}  // namespace

std::string basename_noext(const std::string& path) {
    std::string name = path;
    const auto slash = name.find_last_of("/\\");
    if (slash != std::string::npos) {
        name = name.substr(slash + 1);
    }
    const auto dot = name.rfind('.');
    if (dot != std::string::npos) {
        name = name.substr(0, dot);
    }
    return name;
}

Graph load_mtx(const std::string& path) {
    FILE* fp = std::fopen(path.c_str(), "r");
    if (fp == nullptr) {
        throw std::runtime_error("cannot open graph file: " + path);
    }

    int ch = 0;
    while ((ch = std::fgetc(fp)) == '%') {
        while ((ch = std::fgetc(fp)) != '\n' && ch != EOF) {
        }
    }
    if (ch == EOF) {
        std::fclose(fp);
        throw std::runtime_error("empty graph file: " + path);
    }
    std::ungetc(ch, fp);

    int rows = 0;
    int cols = 0;
    int header_nnz = 0;
    if (std::fscanf(fp, "%d %d %d", &rows, &cols, &header_nnz) != 3) {
        std::fclose(fp);
        throw std::runtime_error("bad Matrix Market header: " + path);
    }

    const int n = std::max(rows, cols);
    std::vector<int> src;
    std::vector<int> dst;
    src.reserve(static_cast<std::size_t>(header_nnz));
    dst.reserve(static_cast<std::size_t>(header_nnz));

    char line[256];
    if (std::fgets(line, sizeof(line), fp) == nullptr) {
    }

    while (std::fgets(line, sizeof(line), fp) != nullptr) {
        if (line[0] == '%' || line[0] == '\n' || line[0] == '\r') {
            continue;
        }

        int r = 0;
        int c = 0;
        if (std::sscanf(line, "%d %d", &r, &c) < 2) {
            continue;
        }
        --r;
        --c;
        if (r < 0 || r >= n || c < 0 || c >= n || r == c) {
            continue;
        }
        src.push_back(r);
        dst.push_back(c);
    }
    std::fclose(fp);

    Graph g;
    g.n = n;
    g.nnz = static_cast<int>(src.size());
    g.name = basename_noext(path);
    g.col_ptr.assign(static_cast<std::size_t>(n) + 1, 0);
    g.row_idx.resize(src.size());
    g.inv_out.assign(static_cast<std::size_t>(n), 0.0f);

    std::vector<int> out_degree(static_cast<std::size_t>(n), 0);
    std::vector<int> in_degree(static_cast<std::size_t>(n), 0);

    for (std::size_t e = 0; e < src.size(); ++e) {
        ++out_degree[static_cast<std::size_t>(src[e])];
        ++in_degree[static_cast<std::size_t>(dst[e])];
    }

    for (int v = 0; v < n; ++v) {
        g.col_ptr[static_cast<std::size_t>(v + 1)] =
            g.col_ptr[static_cast<std::size_t>(v)] + in_degree[static_cast<std::size_t>(v)];
    }

    std::vector<int> cursor(g.col_ptr.begin(), g.col_ptr.begin() + n);
    for (std::size_t e = 0; e < src.size(); ++e) {
        const int target = dst[e];
        const int slot = cursor[static_cast<std::size_t>(target)]++;
        g.row_idx[static_cast<std::size_t>(slot)] = src[e];
    }

    for (int v = 0; v < n; ++v) {
        const int degree = out_degree[static_cast<std::size_t>(v)];
        if (degree > 0) {
            g.inv_out[static_cast<std::size_t>(v)] = 1.0f / static_cast<float>(degree);
        }
    }
    populate_dangling_vertices(g);

    return g;
}

Graph reorder_by_indegree_desc(const Graph& graph) {
    if (graph.n <= 0) {
        return graph;
    }

    std::vector<int> indegree(static_cast<std::size_t>(graph.n), 0);
    std::vector<int> order(static_cast<std::size_t>(graph.n), 0);
    std::iota(order.begin(), order.end(), 0);

    for (int v = 0; v < graph.n; ++v) {
        indegree[static_cast<std::size_t>(v)] =
            graph.col_ptr[static_cast<std::size_t>(v + 1)] -
            graph.col_ptr[static_cast<std::size_t>(v)];
    }

    std::sort(order.begin(), order.end(), [&](int lhs, int rhs) {
        const int lhs_degree = indegree[static_cast<std::size_t>(lhs)];
        const int rhs_degree = indegree[static_cast<std::size_t>(rhs)];
        if (lhs_degree != rhs_degree) {
            return lhs_degree > rhs_degree;
        }
        return lhs < rhs;
    });

    std::vector<int> old_to_new(static_cast<std::size_t>(graph.n), 0);
    for (int new_id = 0; new_id < graph.n; ++new_id) {
        old_to_new[static_cast<std::size_t>(order[static_cast<std::size_t>(new_id)])] =
            new_id;
    }

    Graph reordered;
    reordered.n = graph.n;
    reordered.nnz = graph.nnz;
    reordered.name = graph.name;
    reordered.col_ptr.assign(static_cast<std::size_t>(graph.n) + 1, 0);
    reordered.row_idx.resize(static_cast<std::size_t>(graph.nnz));
    reordered.inv_out.assign(static_cast<std::size_t>(graph.n), 0.0f);

    for (int new_v = 0; new_v < graph.n; ++new_v) {
        const int old_v = order[static_cast<std::size_t>(new_v)];
        const int begin = graph.col_ptr[static_cast<std::size_t>(old_v)];
        const int end = graph.col_ptr[static_cast<std::size_t>(old_v + 1)];
        reordered.col_ptr[static_cast<std::size_t>(new_v + 1)] =
            reordered.col_ptr[static_cast<std::size_t>(new_v)] + (end - begin);
        reordered.inv_out[static_cast<std::size_t>(new_v)] =
            graph.inv_out[static_cast<std::size_t>(old_v)];

        int write = reordered.col_ptr[static_cast<std::size_t>(new_v)];
        for (int e = begin; e < end; ++e) {
            const int old_src = graph.row_idx[static_cast<std::size_t>(e)];
            reordered.row_idx[static_cast<std::size_t>(write++)] =
                old_to_new[static_cast<std::size_t>(old_src)];
        }
    }
    populate_dangling_vertices(reordered);

    return reordered;
}

Graph sort_incoming_sources_asc(const Graph& graph) {
    Graph sorted = graph;
    for (int v = 0; v < sorted.n; ++v) {
        const auto begin = sorted.row_idx.begin() + sorted.col_ptr[static_cast<std::size_t>(v)];
        const auto end = sorted.row_idx.begin() + sorted.col_ptr[static_cast<std::size_t>(v + 1)];
        std::sort(begin, end);
    }
    return sorted;
}
