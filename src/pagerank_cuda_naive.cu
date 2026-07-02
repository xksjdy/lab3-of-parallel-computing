#include "pagerank_cuda.hpp"

#include <cub/cub.cuh>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

enum class UpdateImpl {
    Naive,
    Split3,
};

struct Buckets {
    std::vector<int> low;
    std::vector<int> mid;
    std::vector<int> high;
    std::int64_t e_low = 0;
    std::int64_t e_mid = 0;
    std::int64_t e_high = 0;
};

void cuda_check(cudaError_t status, const char* call, const char* file, int line) {
    if (status != cudaSuccess) {
        throw std::runtime_error(
            std::string(file) + ":" + std::to_string(line) + " " + call + ": " +
            cudaGetErrorString(status));
    }
}

#define CUDA_CHECK(call) cuda_check((call), #call, __FILE__, __LINE__)

template <typename T>
class DeviceBuffer {
public:
    DeviceBuffer() = default;
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;

    ~DeviceBuffer() {
        if (ptr_ != nullptr) {
            cudaFree(ptr_);
        }
    }

    void allocate(std::size_t count) {
        if (count == 0) {
            return;
        }
        CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&ptr_), count * sizeof(T)));
    }

    T* get() const {
        return ptr_;
    }

private:
    T* ptr_ = nullptr;
};

class DeviceBytes {
public:
    DeviceBytes() = default;
    DeviceBytes(const DeviceBytes&) = delete;
    DeviceBytes& operator=(const DeviceBytes&) = delete;

    ~DeviceBytes() {
        if (ptr_ != nullptr) {
            cudaFree(ptr_);
        }
    }

    void allocate(std::size_t bytes) {
        if (bytes == 0) {
            return;
        }
        CUDA_CHECK(cudaMalloc(&ptr_, bytes));
    }

    void* get() const {
        return ptr_;
    }

private:
    void* ptr_ = nullptr;
};

Buckets make_buckets(const Graph& graph, const CudaPageRankConfig& config) {
    Buckets buckets;
    buckets.low.reserve(static_cast<std::size_t>(graph.n));
    buckets.mid.reserve(static_cast<std::size_t>(graph.n / 8));
    buckets.high.reserve(static_cast<std::size_t>(graph.n / 64));

    for (int v = 0; v < graph.n; ++v) {
        const int degree = graph.col_ptr[static_cast<std::size_t>(v + 1)] -
                           graph.col_ptr[static_cast<std::size_t>(v)];
        if (degree < config.split_low) {
            buckets.low.push_back(v);
            buckets.e_low += degree;
        } else if (degree < config.split_high) {
            buckets.mid.push_back(v);
            buckets.e_mid += degree;
        } else {
            buckets.high.push_back(v);
            buckets.e_high += degree;
        }
    }

    return buckets;
}

void copy_vertices_to_device(DeviceBuffer<int>& dst, const std::vector<int>& src) {
    if (src.empty()) {
        return;
    }
    CUDA_CHECK(cudaMemcpy(
        dst.get(),
        src.data(),
        src.size() * sizeof(int),
        cudaMemcpyHostToDevice));
}

__device__ __forceinline__ float load_read_only(const float* ptr, int idx) {
    return __ldg(ptr + idx);
}

__global__ void gather_dangling_kernel(
    int n_dangling,
    const int* __restrict__ dangling_vertices,
    const float* __restrict__ rank_old,
    float* __restrict__ dangling_vals) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_dangling) {
        return;
    }
    const int v = dangling_vertices[idx];
    dangling_vals[idx] = load_read_only(rank_old, v);
}

__device__ float accumulate_incoming(
    int v,
    const int* __restrict__ col_ptr,
    const int* __restrict__ row_idx,
    const float* __restrict__ inv_out,
    const float* __restrict__ rank_old) {
    float incoming = 0.0f;
    for (int e = col_ptr[v]; e < col_ptr[v + 1]; ++e) {
        const int u = row_idx[e];
        incoming += load_read_only(rank_old, u) * load_read_only(inv_out, u);
    }
    return incoming;
}

__global__ void pagerank_naive_kernel(
    int n,
    const int* __restrict__ col_ptr,
    const int* __restrict__ row_idx,
    const float* __restrict__ inv_out,
    const float* __restrict__ rank_old,
    float* __restrict__ rank_new,
    float* __restrict__ residual,
    float alpha,
    float base) {
    const int v = blockIdx.x * blockDim.x + threadIdx.x;
    if (v >= n) {
        return;
    }

    const float next =
        base + alpha * accumulate_incoming(v, col_ptr, row_idx, inv_out, rank_old);
    rank_new[v] = next;
    residual[v] = fabsf(next - load_read_only(rank_old, v));
}

__global__ void pagerank_low_kernel(
    int n_low,
    const int* __restrict__ low_vertices,
    const int* __restrict__ col_ptr,
    const int* __restrict__ row_idx,
    const float* __restrict__ inv_out,
    const float* __restrict__ rank_old,
    float* __restrict__ rank_new,
    float* __restrict__ residual,
    float alpha,
    float base) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_low) {
        return;
    }

    const int v = low_vertices[idx];
    const float next =
        base + alpha * accumulate_incoming(v, col_ptr, row_idx, inv_out, rank_old);
    rank_new[v] = next;
    residual[v] = fabsf(next - load_read_only(rank_old, v));
}

__global__ void pagerank_mid_kernel(
    int n_mid,
    const int* __restrict__ mid_vertices,
    const int* __restrict__ col_ptr,
    const int* __restrict__ row_idx,
    const float* __restrict__ inv_out,
    const float* __restrict__ rank_old,
    float* __restrict__ rank_new,
    float* __restrict__ residual,
    float alpha,
    float base) {
    const int global_thread = blockIdx.x * blockDim.x + threadIdx.x;
    const int warp_id = global_thread >> 5;
    const int lane = threadIdx.x & 31;

    if (warp_id >= n_mid) {
        return;
    }

    const int v = mid_vertices[warp_id];
    float incoming = 0.0f;
    for (int e = col_ptr[v] + lane; e < col_ptr[v + 1]; e += 32) {
        const int u = row_idx[e];
        incoming += load_read_only(rank_old, u) * load_read_only(inv_out, u);
    }

    for (int offset = 16; offset > 0; offset >>= 1) {
        incoming += __shfl_down_sync(0xffffffff, incoming, offset);
    }

    if (lane == 0) {
        const float next = base + alpha * incoming;
        rank_new[v] = next;
        residual[v] = fabsf(next - load_read_only(rank_old, v));
    }
}

__global__ void pagerank_high_kernel(
    int n_high,
    const int* __restrict__ high_vertices,
    const int* __restrict__ col_ptr,
    const int* __restrict__ row_idx,
    const float* __restrict__ inv_out,
    const float* __restrict__ rank_old,
    float* __restrict__ rank_new,
    float* __restrict__ residual,
    float alpha,
    float base) {
    extern __shared__ float shared[];

    if (blockIdx.x >= n_high) {
        return;
    }

    const int tid = threadIdx.x;
    const int v = high_vertices[blockIdx.x];
    float incoming = 0.0f;

    for (int e = col_ptr[v] + tid; e < col_ptr[v + 1]; e += blockDim.x) {
        const int u = row_idx[e];
        incoming += load_read_only(rank_old, u) * load_read_only(inv_out, u);
    }

    shared[tid] = incoming;
    __syncthreads();

    for (int offset = blockDim.x / 2; offset >= 32; offset >>= 1) {
        if (tid < offset) {
            shared[tid] += shared[tid + offset];
        }
        __syncthreads();
    }

    if (tid < 32) {
        float value = shared[tid];
        for (int offset = 16; offset > 0; offset >>= 1) {
            value += __shfl_down_sync(0xffffffff, value, offset);
        }

        if (tid == 0) {
            const float next = base + alpha * value;
            rank_new[v] = next;
            residual[v] = fabsf(next - load_read_only(rank_old, v));
        }
    }
}

template <typename Fn>
double time_cuda_phase(cudaEvent_t start, cudaEvent_t stop, Fn&& fn) {
    CUDA_CHECK(cudaEventRecord(start));
    fn();
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));

    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
    return static_cast<double>(ms);
}

void launch_update(
    UpdateImpl impl,
    int n,
    int block_size,
    const Buckets& buckets,
    const DeviceBuffer<int>& d_low,
    const DeviceBuffer<int>& d_mid,
    const DeviceBuffer<int>& d_high,
    const int* d_col_ptr,
    const int* d_row_idx,
    const float* d_inv_out,
    const float* rank_old,
    float* rank_new,
    float* d_residual,
    float alpha,
    float base) {
    if (impl == UpdateImpl::Naive) {
        const int grid_size = (n + block_size - 1) / block_size;
        pagerank_naive_kernel<<<grid_size, block_size>>>(
            n,
            d_col_ptr,
            d_row_idx,
            d_inv_out,
            rank_old,
            rank_new,
            d_residual,
            alpha,
            base);
        CUDA_CHECK(cudaGetLastError());
        return;
    }

    const int n_low = static_cast<int>(buckets.low.size());
    const int n_mid = static_cast<int>(buckets.mid.size());
    const int n_high = static_cast<int>(buckets.high.size());

    if (n_low > 0) {
        const int low_grid = (n_low + block_size - 1) / block_size;
        pagerank_low_kernel<<<low_grid, block_size>>>(
            n_low,
            d_low.get(),
            d_col_ptr,
            d_row_idx,
            d_inv_out,
            rank_old,
            rank_new,
            d_residual,
            alpha,
            base);
        CUDA_CHECK(cudaGetLastError());
    }

    if (n_mid > 0) {
        const int mid_threads = n_mid * 32;
        const int mid_grid = (mid_threads + block_size - 1) / block_size;
        pagerank_mid_kernel<<<mid_grid, block_size>>>(
            n_mid,
            d_mid.get(),
            d_col_ptr,
            d_row_idx,
            d_inv_out,
            rank_old,
            rank_new,
            d_residual,
            alpha,
            base);
        CUDA_CHECK(cudaGetLastError());
    }

    if (n_high > 0) {
        pagerank_high_kernel<<<n_high, block_size, block_size * sizeof(float)>>>(
            n_high,
            d_high.get(),
            d_col_ptr,
            d_row_idx,
            d_inv_out,
            rank_old,
            rank_new,
            d_residual,
            alpha,
            base);
        CUDA_CHECK(cudaGetLastError());
    }
}

CudaPageRankResult run_pagerank_cuda(
    UpdateImpl impl,
    const Graph& graph,
    const PageRankParams& params,
    const CudaPageRankConfig& config,
    std::vector<float>* rank_out) {
    if (graph.n <= 0) {
        throw std::invalid_argument("graph must contain at least one vertex");
    }

    int device = 0;
    CUDA_CHECK(cudaGetDevice(&device));

    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, device));

    const int n = graph.n;
    const int nnz = graph.nnz;
    const int n_dangling = static_cast<int>(graph.dangling_vertices.size());
    constexpr int block_size = 256;
    const int dangling_grid_size = (n_dangling + block_size - 1) / block_size;
    const Buckets buckets = make_buckets(graph, config);

    DeviceBuffer<int> d_col_ptr;
    DeviceBuffer<int> d_row_idx;
    DeviceBuffer<int> d_low;
    DeviceBuffer<int> d_mid;
    DeviceBuffer<int> d_high;
    DeviceBuffer<int> d_dangling_vertices;
    DeviceBuffer<float> d_inv_out;
    DeviceBuffer<float> d_rank_old;
    DeviceBuffer<float> d_rank_new;
    DeviceBuffer<float> d_residual;
    DeviceBuffer<float> d_dangling_vals;
    DeviceBuffer<float> d_scalar;

    d_col_ptr.allocate(static_cast<std::size_t>(n) + 1);
    d_row_idx.allocate(static_cast<std::size_t>(nnz));
    d_inv_out.allocate(static_cast<std::size_t>(n));
    d_rank_old.allocate(static_cast<std::size_t>(n));
    d_rank_new.allocate(static_cast<std::size_t>(n));
    d_residual.allocate(static_cast<std::size_t>(n));
    d_dangling_vertices.allocate(static_cast<std::size_t>(n_dangling));
    d_dangling_vals.allocate(static_cast<std::size_t>(n_dangling));
    d_scalar.allocate(1);

    if (impl == UpdateImpl::Split3) {
        d_low.allocate(buckets.low.size());
        d_mid.allocate(buckets.mid.size());
        d_high.allocate(buckets.high.size());
    }

    std::size_t dangling_temp_bytes = 0;
    std::size_t residual_temp_bytes = 0;
    if (n_dangling > 0) {
        CUDA_CHECK(cub::DeviceReduce::Sum(
            nullptr, dangling_temp_bytes, d_dangling_vals.get(), d_scalar.get(), n_dangling));
    }
    CUDA_CHECK(cub::DeviceReduce::Sum(
        nullptr, residual_temp_bytes, d_residual.get(), d_scalar.get(), n));

    DeviceBytes d_reduce_temp;
    d_reduce_temp.allocate(std::max(dangling_temp_bytes, residual_temp_bytes));

    cudaEvent_t start = nullptr;
    cudaEvent_t stop = nullptr;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    CudaPageRankResult result;
    result.device_name = prop.name;
    result.device_major = prop.major;
    result.device_minor = prop.minor;
    result.split_low = config.split_low;
    result.split_high = config.split_high;
    result.n_dangling = n_dangling;
    result.n_low = static_cast<int>(buckets.low.size());
    result.n_mid = static_cast<int>(buckets.mid.size());
    result.n_high = static_cast<int>(buckets.high.size());
    result.e_low = buckets.e_low;
    result.e_mid = buckets.e_mid;
    result.e_high = buckets.e_high;

    const std::vector<float> initial_rank(
        static_cast<std::size_t>(n), 1.0f / static_cast<float>(n));

    result.h2d_ms = time_cuda_phase(start, stop, [&] {
        CUDA_CHECK(cudaMemcpy(
            d_col_ptr.get(), graph.col_ptr.data(),
            (static_cast<std::size_t>(n) + 1) * sizeof(int),
            cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(
            d_row_idx.get(), graph.row_idx.data(),
            static_cast<std::size_t>(nnz) * sizeof(int),
            cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(
            d_inv_out.get(), graph.inv_out.data(),
            static_cast<std::size_t>(n) * sizeof(float),
            cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(
            d_rank_old.get(), initial_rank.data(),
            static_cast<std::size_t>(n) * sizeof(float),
            cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemset(
            d_rank_new.get(), 0, static_cast<std::size_t>(n) * sizeof(float)));
        CUDA_CHECK(cudaMemset(
            d_residual.get(), 0, static_cast<std::size_t>(n) * sizeof(float)));
        if (n_dangling > 0) {
            CUDA_CHECK(cudaMemcpy(
                d_dangling_vertices.get(), graph.dangling_vertices.data(),
                static_cast<std::size_t>(n_dangling) * sizeof(int),
                cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemset(
                d_dangling_vals.get(), 0,
                static_cast<std::size_t>(n_dangling) * sizeof(float)));
        }

        if (impl == UpdateImpl::Split3) {
            copy_vertices_to_device(d_low, buckets.low);
            copy_vertices_to_device(d_mid, buckets.mid);
            copy_vertices_to_device(d_high, buckets.high);
        }
    });

    if (n_dangling > 0) {
        gather_dangling_kernel<<<1, 1>>>(
            1, d_dangling_vertices.get(), d_rank_old.get(), d_dangling_vals.get());
        CUDA_CHECK(cudaGetLastError());
    }
    pagerank_naive_kernel<<<1, 1>>>(
        1,
        d_col_ptr.get(),
        d_row_idx.get(),
        d_inv_out.get(),
        d_rank_old.get(),
        d_rank_new.get(),
        d_residual.get(),
        params.alpha,
        (1.0f - params.alpha) / static_cast<float>(n));
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cub::DeviceReduce::Sum(
        d_reduce_temp.get(), residual_temp_bytes, d_residual.get(), d_scalar.get(), 1));
    CUDA_CHECK(cudaDeviceSynchronize());

    int final_iter = params.max_iters;
    float* rank_old = d_rank_old.get();
    float* rank_new = d_rank_new.get();

    for (int iter = 0; iter < params.max_iters; ++iter) {
        float dangling = 0.0f;
        if (n_dangling > 0) {
            result.dangling_reduce_ms += time_cuda_phase(start, stop, [&] {
                gather_dangling_kernel<<<dangling_grid_size, block_size>>>(
                    n_dangling, d_dangling_vertices.get(), rank_old, d_dangling_vals.get());
                CUDA_CHECK(cudaGetLastError());
                CUDA_CHECK(cub::DeviceReduce::Sum(
                    d_reduce_temp.get(),
                    dangling_temp_bytes,
                    d_dangling_vals.get(),
                    d_scalar.get(),
                    n_dangling));
                CUDA_CHECK(cudaMemcpy(
                    &dangling, d_scalar.get(), sizeof(float), cudaMemcpyDeviceToHost));
            });
        }

        const float base =
            (1.0f - params.alpha) / static_cast<float>(n) +
            params.alpha * dangling / static_cast<float>(n);

        result.update_ms += time_cuda_phase(start, stop, [&] {
            launch_update(
                impl,
                n,
                block_size,
                buckets,
                d_low,
                d_mid,
                d_high,
                d_col_ptr.get(),
                d_row_idx.get(),
                d_inv_out.get(),
                rank_old,
                rank_new,
                d_residual.get(),
                params.alpha,
                base);
        });

        float delta = 0.0f;
        result.residual_reduce_ms += time_cuda_phase(start, stop, [&] {
            CUDA_CHECK(cub::DeviceReduce::Sum(
                d_reduce_temp.get(),
                residual_temp_bytes,
                d_residual.get(),
                d_scalar.get(),
                n));
            CUDA_CHECK(cudaMemcpy(
                &delta, d_scalar.get(), sizeof(float), cudaMemcpyDeviceToHost));
        });

        std::swap(rank_old, rank_new);
        final_iter = iter + 1;
        if (delta < params.eps) {
            break;
        }
    }

    result.iterations = final_iter;
    result.total_ms =
        result.dangling_reduce_ms + result.update_ms + result.residual_reduce_ms;
    result.per_iter_ms =
        result.iterations > 0 ? result.total_ms / static_cast<double>(result.iterations) : 0.0;

    if (rank_out != nullptr) {
        rank_out->resize(static_cast<std::size_t>(n));
        result.d2h_ms = time_cuda_phase(start, stop, [&] {
            CUDA_CHECK(cudaMemcpy(
                rank_out->data(), rank_old,
                static_cast<std::size_t>(n) * sizeof(float),
                cudaMemcpyDeviceToHost));
        });
    }

    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));

    return result;
}

}  // namespace

CudaPageRankResult pagerank_cuda_naive(
    const Graph& graph,
    const PageRankParams& params,
    const CudaPageRankConfig& config,
    std::vector<float>* rank_out) {
    return run_pagerank_cuda(UpdateImpl::Naive, graph, params, config, rank_out);
}

CudaPageRankResult pagerank_cuda_split3(
    const Graph& graph,
    const PageRankParams& params,
    const CudaPageRankConfig& config,
    std::vector<float>* rank_out) {
    return run_pagerank_cuda(UpdateImpl::Split3, graph, params, config, rank_out);
}
