// Dense N x D matrix stored in one contiguous, 64-byte aligned block (row-major),
// and the I/O for the binary format written by scripts/matrix_io.py:
//   int64 N, int64 D, then N*D float64 values row by row.
#pragma once

#include <cstddef>
#include <cstdlib>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>

constexpr std::size_t kCacheLine = 64;   // bytes; alignment of the data block

struct FreeDeleter {
    template <typename T>
    void operator()(T* p) const noexcept { std::free(p); }
};

// T is double for the pipeline; float is used only for the float-vs-double experiment.
template <typename T>
struct MatrixT {
    std::size_t rows = 0;   // N, time instants
    std::size_t cols = 0;   // D, sensors
    std::unique_ptr<T[], FreeDeleter> data;   // element (i, j) is data[i * cols + j]

    T& at(std::size_t i, std::size_t j) { return data[i * cols + j]; }
    T at(std::size_t i, std::size_t j) const { return data[i * cols + j]; }
};

using Matrix = MatrixT<double>;

// Allocate an uninitialized rows x cols matrix whose first element starts on a cache line.
template <typename T>
MatrixT<T> allocate_matrix(std::size_t rows, std::size_t cols) {
    if (rows != 0 && cols > std::numeric_limits<std::size_t>::max() / sizeof(T) / rows) {
        throw std::runtime_error("matrix too large");
    }
    const std::size_t bytes = rows * cols * sizeof(T);
    // std::aligned_alloc requires the size to be a multiple of the alignment: round up
    std::size_t padded = (bytes + kCacheLine - 1) / kCacheLine * kCacheLine;
    if (padded == 0) padded = kCacheLine;

    auto* p = static_cast<T*>(std::aligned_alloc(kCacheLine, padded));
    if (p == nullptr) {
        throw std::runtime_error("cannot allocate " + std::to_string(bytes) + " bytes");
    }
    MatrixT<T> m;
    m.rows = rows;
    m.cols = cols;
    m.data.reset(p);
    return m;
}

// Copy of X with every element rounded to float (for the float-vs-double experiment).
MatrixT<float> to_float(const Matrix& X);

// Load a matrix file; throws std::runtime_error with a clear message on any problem.
Matrix load_matrix(const std::string& path);

// Read the values of a matrix file again into an existing matrix of the same shape (no new
// allocation). Used by the in-place pipeline to restore the input before every timed run.
void reload_matrix(const std::string& path, Matrix& m);

// Save rows x cols doubles (row-major) in the same format; used to hand results to the
// Python validation scripts.
void save_matrix(const std::string& path, const double* data, std::size_t rows, std::size_t cols);
