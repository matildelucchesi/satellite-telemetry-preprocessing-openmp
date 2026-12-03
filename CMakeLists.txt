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

# Common code: matrix storage, file I/O, pipeline stages
add_library(matrix STATIC src/matrix.cpp src/stats.cpp)
target_include_directories(matrix PUBLIC src)
target_compile_options(matrix PUBLIC -Wall -Wextra -march=native)

# Check that C++ reads the matrix file exactly as NumPy does
add_executable(check_load src/check_load.cpp)
target_link_libraries(check_load PRIVATE matrix)

# Stage 1: per-column statistics
add_executable(stats src/stats_main.cpp)
target_link_libraries(stats PRIVATE matrix)

# Stage 1, numerical experiment: two-pass vs Welford, float vs double
add_executable(stats_precision src/stats_precision.cpp)
target_link_libraries(stats_precision PRIVATE matrix)
