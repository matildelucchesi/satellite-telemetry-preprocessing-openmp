// Dense N x D matrix of doubles stored in one contiguous, 64-byte aligned block (row-major),
// and the loader for the binary format written by scripts/matrix_io.py:
//   int64 N, int64 D, then N*D float64 values row by row.
#pragma once

#include <cstddef>
#include <cstdlib>
#include <memory>
#include <string>

constexpr std::size_t kCacheLine = 64;   // bytes; alignment of the data block

struct FreeDeleter {
    void operator()(double* p) const noexcept { std::free(p); }
};

struct Matrix {
    std::size_t rows = 0;   // N, time instants
    std::size_t cols = 0;   // D, sensors
    std::unique_ptr<double[], FreeDeleter> data;   // element (i, j) is data[i * cols + j]

    double& at(std::size_t i, std::size_t j) { return data[i * cols + j]; }
    double at(std::size_t i, std::size_t j) const { return data[i * cols + j]; }
};

// Allocate an uninitialized rows x cols matrix whose first element starts on a cache line.
Matrix allocate_matrix(std::size_t rows, std::size_t cols);

// Load a matrix file; throws std::runtime_error with a clear message on any problem.
Matrix load_matrix(const std::string& path);
