#include "matrix.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <stdexcept>

#include <fcntl.h>   // posix_fadvise (POSIX, Linux)

MatrixT<float> to_float(const Matrix& X) {
    MatrixT<float> F = allocate_matrix<float>(X.rows, X.cols);
    const std::size_t count = X.rows * X.cols;
    for (std::size_t k = 0; k < count; ++k) {
        F.data[k] = static_cast<float>(X.data[k]);
    }
    return F;
}

namespace {

using FilePtr = std::unique_ptr<std::FILE, int (*)(std::FILE*)>;

// Open a matrix file, read and check its header and size; the file is left positioned on the
// first value. Throws std::runtime_error with a clear message on any problem.
FilePtr open_matrix_file(const std::string& path, std::size_t& rows, std::size_t& cols) {
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (f == nullptr) {
        throw std::runtime_error("cannot open " + path);
    }
    // close the file on every exit path, including exceptions
    FilePtr guard(f, &std::fclose);

    // header: N and D as 64-bit integers
    std::int64_t header[2];
    if (std::fread(header, sizeof(std::int64_t), 2, f) != 2) {
        throw std::runtime_error(path + ": file too short for the header");
    }
    if (header[0] <= 0 || header[1] <= 0) {
        throw std::runtime_error(path + ": invalid header (N or D not positive)");
    }
    rows = static_cast<std::size_t>(header[0]);
    cols = static_cast<std::size_t>(header[1]);

    // same check as read_matrix in Python: size must be 16 + 8*N*D bytes
    const std::uintmax_t expected = 2 * sizeof(std::int64_t) + std::uintmax_t{rows} * cols * sizeof(double);
    const std::uintmax_t actual = std::filesystem::file_size(path);
    if (actual != expected) {
        throw std::runtime_error(path + ": size is " + std::to_string(actual) + " bytes, expected " +
                                 std::to_string(expected) + " for N=" + std::to_string(rows) +
                                 ", D=" + std::to_string(cols));
    }
    return guard;
}

// Read the N*D values in chunks. After each chunk the kernel is told that the file pages just
// read are no longer needed (posix_fadvise DONTNEED), so its page cache does not keep a second
// copy of the file. Without this, with the 9 GB ESA matrix and ~15 GiB of RAM, the kernel moved
// pages of the matrix itself to swap to make room for the cache, and the first stage after a
// load had to bring them back from disk (measured: statistics 1.2-5.7 s instead of ~1 s).
void read_values(std::FILE* f, const std::string& path, Matrix& m) {
    constexpr std::size_t kChunk = std::size_t{32} << 20;   // values per chunk (256 MB)
    const std::size_t count = m.rows * m.cols;
    const int fd = fileno(f);
    off_t offset = static_cast<off_t>(2 * sizeof(std::int64_t));
    for (std::size_t k = 0; k < count; k += kChunk) {
        const std::size_t n = std::min(kChunk, count - k);
        if (std::fread(m.data.get() + k, sizeof(double), n, f) != n) {
            throw std::runtime_error(path + ": read error");
        }
        const off_t bytes = static_cast<off_t>(n * sizeof(double));
        posix_fadvise(fd, offset, bytes, POSIX_FADV_DONTNEED);   // a hint: errors are harmless
        offset += bytes;
    }
}

}  // namespace

Matrix load_matrix(const std::string& path) {
    std::size_t rows = 0, cols = 0;
    FilePtr f = open_matrix_file(path, rows, cols);
    Matrix m = allocate_matrix<double>(rows, cols);
    read_values(f.get(), path, m);
    return m;
}

void reload_matrix(const std::string& path, Matrix& m) {
    std::size_t rows = 0, cols = 0;
    FilePtr f = open_matrix_file(path, rows, cols);
    if (rows != m.rows || cols != m.cols) {
        throw std::runtime_error(path + ": shape changed since the first load");
    }
    read_values(f.get(), path, m);
}

void save_matrix(const std::string& path, const double* data, std::size_t rows, std::size_t cols) {
    std::FILE* f = std::fopen(path.c_str(), "wb");
    if (f == nullptr) {
        throw std::runtime_error("cannot create " + path);
    }
    std::unique_ptr<std::FILE, int (*)(std::FILE*)> guard(f, &std::fclose);

    const std::int64_t header[2] = {static_cast<std::int64_t>(rows), static_cast<std::int64_t>(cols)};
    const std::size_t count = rows * cols;
    if (std::fwrite(header, sizeof(std::int64_t), 2, f) != 2 ||
        std::fwrite(data, sizeof(double), count, f) != count) {
        throw std::runtime_error(path + ": write error");
    }
}
