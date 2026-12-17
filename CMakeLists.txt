cmake_minimum_required(VERSION 3.20)
project(satellite_telemetry_preprocessing LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Default to the measurement build (-O3) when no build type is given
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()
set(CMAKE_CXX_FLAGS_RELEASE "-O3")

find_package(OpenMP REQUIRED)

# Vectorization switch, for the "with vs without SIMD" comparison:
#   cmake -S . -B build-novec -DENABLE_SIMD=OFF
# turns off automatic vectorization and empties the explicit "omp simd" requests (src/simd.hpp).
option(ENABLE_SIMD "Vectorize loops (SIMD)" ON)

# Common code: matrix storage, file I/O, pipeline stages
add_library(matrix STATIC src/matrix.cpp src/stats.cpp src/normalize.cpp src/covariance.cpp src/pca.cpp src/column_sums.cpp src/layout.cpp)
target_include_directories(matrix PUBLIC src)
target_compile_options(matrix PUBLIC -Wall -Wextra -march=native)
target_link_libraries(matrix PUBLIC OpenMP::OpenMP_CXX)
if(NOT ENABLE_SIMD)
    target_compile_options(matrix PUBLIC -fno-tree-vectorize)
    target_compile_definitions(matrix PUBLIC DISABLE_SIMD)
endif()

# Check that C++ reads the matrix file exactly as NumPy does
add_executable(check_load src/check_load.cpp)
target_link_libraries(check_load PRIVATE matrix)

# Stage 1: per-column statistics
add_executable(stats src/stats_main.cpp)
target_link_libraries(stats PRIVATE matrix)

# Stage 1, numerical experiment: two-pass vs Welford, float vs double
add_executable(stats_precision src/stats_precision.cpp)
target_link_libraries(stats_precision PRIVATE matrix)

# Stage 2: z-score and min-max normalization
add_executable(normalize src/normalize_main.cpp)
target_link_libraries(normalize PRIVATE matrix)

# Stage 3a: covariance matrix (simple and blocked)
add_executable(covariance src/covariance_main.cpp)
target_link_libraries(covariance PRIVATE matrix)

# Stages 3b-3c and whole sequential pipeline: power iteration, PCA projection
add_executable(pca src/pca_main.cpp)
target_link_libraries(pca PRIVATE matrix)

# Parallel experiment: reduction strategies (reduction, critical, atomic, false sharing)
add_executable(reduction_variants src/reduction_variants_main.cpp)
target_link_libraries(reduction_variants PRIVATE matrix)

# Layout experiment: row-major by rows, row-major by columns, column-major by columns
add_executable(layout src/layout_main.cpp)
target_link_libraries(layout PRIVATE matrix)

# Memory bandwidth benchmark (STREAM-style): memory roof for the roofline
add_executable(bandwidth src/bandwidth_main.cpp)
target_link_libraries(bandwidth PRIVATE matrix)

# Compute peak benchmark (FMA throughput, AVX2 and scalar): compute roof for the roofline
add_executable(peak_flops src/peak_flops_main.cpp)
target_link_libraries(peak_flops PRIVATE matrix)

# Effective core frequency (chain of dependent additions): documents the clock during measurements
add_executable(frequency src/frequency_main.cpp)
target_link_libraries(frequency PRIVATE matrix)
