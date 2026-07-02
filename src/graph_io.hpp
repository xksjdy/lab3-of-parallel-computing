#pragma once

#include <string>
#include <vector>

struct Graph {
    int n = 0;
    int nnz = 0;
    std::vector<int> col_ptr;
    std::vector<int> row_idx;
    std::vector<float> inv_out;
    std::vector<int> dangling_vertices;
    std::string name;
};

std::string basename_noext(const std::string& path);
Graph load_mtx(const std::string& path);
Graph reorder_by_indegree_desc(const Graph& graph);
Graph sort_incoming_sources_asc(const Graph& graph);
