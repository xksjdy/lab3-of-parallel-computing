cmake_minimum_required(VERSION 3.20)

project(lab3_bitonic_pagerank LANGUAGES CXX)

include(CheckLanguage)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

add_executable(bitonic_ring_sim
    src/bitonic_ring_sim.cpp
)

add_executable(pr_cpu_bench
    src/graph_io.cpp
    src/pagerank_cpu.cpp
    src/pr_cpu_bench.cpp
)

find_package(OpenMP)

if(OpenMP_CXX_FOUND)
    target_link_libraries(pr_cpu_bench PRIVATE OpenMP::OpenMP_CXX)
    target_compile_definitions(pr_cpu_bench PRIVATE LAB3_HAS_OPENMP=1)
endif()

check_language(CUDA)
if(CMAKE_CUDA_COMPILER)
    enable_language(CUDA)
    set(CMAKE_CUDA_STANDARD 17)
    set(CMAKE_CUDA_STANDARD_REQUIRED ON)

    add_executable(pr_bench
        src/graph_io.cpp
        src/pagerank_cpu.cpp
        src/pagerank_cuda_naive.cu
        src/pr_bench.cpp
    )

    # CUDA 12.8 can JIT compute_90 PTX on RTX 50-series GPUs used in this lab.
    set_property(TARGET pr_bench PROPERTY CUDA_ARCHITECTURES 90-virtual)

    if(OpenMP_CXX_FOUND)
        target_link_libraries(pr_bench PRIVATE OpenMP::OpenMP_CXX)
        target_compile_definitions(pr_bench PRIVATE LAB3_HAS_OPENMP=1)
    endif()
else()
    message(STATUS "CUDA compiler not found; pr_bench target will not be built")
endif()

if(MSVC)
    target_compile_options(bitonic_ring_sim PRIVATE /W4)
    target_compile_options(pr_cpu_bench PRIVATE /W4)
    if(TARGET pr_bench)
        target_compile_options(pr_bench PRIVATE $<$<COMPILE_LANGUAGE:CXX>:/W4>)
    endif()
else()
    target_compile_options(bitonic_ring_sim PRIVATE -Wall -Wextra -Wpedantic)
    target_compile_options(pr_cpu_bench PRIVATE -Wall -Wextra -Wpedantic)
    if(TARGET pr_bench)
        target_compile_options(pr_bench PRIVATE
            $<$<COMPILE_LANGUAGE:CXX>:-Wall -Wextra -Wpedantic>
            $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>
        )
    endif()
endif()
