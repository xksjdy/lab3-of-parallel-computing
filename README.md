# Lab3：双调排序环网络映射与 CUDA PageRank 并行实验

本仓库是并行计算技术 Lab3 最终提交版，包含：

- 一维环网络上的双调排序逻辑仿真源码。
- CUDA PageRank 的 CPU 参照、naive GPU 基线、degree-aware 三桶 kernel、阈值搜索与重排序消融源码。
- 实验脚本、整理后的 CSV 结果与 SVG 图表。
- 合并算法分析与 GPU 编程实验的 PDF 报告。

## 项目结构

```text
./
├── src/        # C++ / CUDA 源码
├── scripts/    # 批量运行、profiling 指标提取和绘图脚本
├── results/    # 整理后的实验结果 CSV 与 SVG 图表
├── report/     # 最终 PDF 报告
├── data/       # 数据集占位目录，默认不提交大文件
└── CMakeLists.txt
```

最终报告位于：

```text
report/双调排序环网络映射与CUDA_PageRank并行实验报告.pdf
```

## 数据集

实验使用与 Lab2 相同的四个 `.mtx` 图数据集：

| 数据集 | 顶点数 | 边数 | 类型 |
|--------|--------|------|------|
| `kronecker_16.mtx` | 65,536 | 1,048,576 | 合成幂律图 |
| `kronecker_20.mtx` | 1,048,576 | 16,777,216 | 合成幂律图 |
| `web-Google.mtx` | 916,428 | 5,105,039 | 真实 Web 图 |
| `soc-LiveJournal1.mtx` | 4,847,571 | 68,475,391 | 真实社交图 |

为避免重复提交大体积数据，`data/` 只保留占位文件。复现实验时可将数据集放入 `data/`，或在运行脚本时传入已有数据目录。

## 构建

CPU 目标：

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --target bitonic_ring_sim pr_cpu_bench -j
```

CUDA 目标：

```bash
CUDACXX=/usr/local/cuda-12.8/bin/nvcc cmake -S . -B build-cuda -DCMAKE_BUILD_TYPE=Release
cmake --build build-cuda --target pr_bench -j
```

## 运行示例

双调排序逻辑环仿真：

```bash
./build/bitonic_ring_sim --mode nproc --n 1024 --seed 1
./build/bitonic_ring_sim --mode pproc --n 1048576 --p 16 --seed 1
bash scripts/run_bitonic_sim.sh
```

CPU PageRank 参照：

```bash
./build/pr_cpu_bench --graph data/kronecker_16.mtx --impl cpu_serial --verify
./build/pr_cpu_bench --graph data/kronecker_16.mtx --impl openmp_guided --threads 16 --verify
```

CUDA PageRank：

```bash
./build-cuda/pr_bench --graph data/kronecker_16.mtx --impl cuda_naive --verify
./build-cuda/pr_bench --graph data/kronecker_16.mtx --impl cuda_split3 --verify
./build-cuda/pr_bench --graph data/kronecker_16.mtx --impl cuda_split3 --split-low 64 --split-high 512 --verify
./build-cuda/pr_bench --graph data/kronecker_16.mtx --impl cuda_split3 --reorder indegree_desc_incoming_src_asc --split-low 64 --split-high 512 --verify
```

批量实验与图表生成：

```bash
bash scripts/run_cuda_matrix.sh data results

python scripts/plot_results.py \
  --cpu results/lab2_cpu_baselines.csv \
  --cuda results/cuda_matrix_20260701_154013.csv \
  --summary results/summary.csv \
  --fig-dir results/figures
```

## 结果文件

| 文件 | 说明 |
|------|------|
| `results/bitonic_ring_summary.csv` | 双调排序逻辑环仿真结果。 |
| `results/lab2_cpu_baselines.csv` | Lab2 CPU 串行与 OpenMP guided 16T 参照。 |
| `results/cuda_matrix_20260701_154013.csv` | CUDA PageRank 完整实验矩阵。 |
| `results/cuda_split_sweep_20260701_154013.csv` | split3 阈值搜索结果。 |
| `results/summary.csv` | 报告使用的性能汇总表。 |
| `results/nsight_profile_metrics*.csv` | Nsight Compute 指标整理结果。 |
| `results/figures/*.svg` | 报告图表。 |

## 环境

实验环境为个人 PC：

- CPU：Intel Core Ultra 9 275HX，32 GB DDR5-5600
- GPU：NVIDIA GeForce RTX 5070 Ti Laptop GPU
- CUDA：12.8
- Profiling：Nsight Compute 2025.1.0.0
