#include "matrix.hpp"

#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <stdexcept>

MatrixT<float> to_float(const Matrix& X) {
    MatrixT<float> F = allocate_matrix<float>(X.rows, X.cols);
    const std::size_t count = X.rows * X.cols;
    for (std::size_t k = 0; k < count; ++k) {
        F.data[k] = static_cast<float>(X.data[k]);
    }
    return F;
}

Matrix load_matrix(const std::string& path) {
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (f == nullptr) {
        throw std::runtime_error("cannot open " + path);
    }
    // close the file on every exit path, including exceptions
    std::unique_ptr<std::FILE, int (*)(std::FILE*)> guard(f, &std::fclose);

    // header: N and D as 64-bit integers
    std::int64_t header[2];
    if (std::fread(header, sizeof(std::int64_t), 2, f) != 2) {
        throw std::runtime_error(path + ": file too short for the header");
    }
    if (header[0] <= 0 || header[1] <= 0) {
        throw std::runtime_error(path + ": invalid header (N or D not positive)");
    }
    const auto rows = static_cast<std::size_t>(header[0]);
    const auto cols = static_cast<std::size_t>(header[1]);

    // same check as read_matrix in Python: size must be 16 + 8*N*D bytes
    const std::uintmax_t expected = 2 * sizeof(std::int64_t) + std::uintmax_t{rows} * cols * sizeof(double);
    const std::uintmax_t actual = std::filesystem::file_size(path);
    if (actual != expected) {
        throw std::runtime_error(path + ": size is " + std::to_string(actual) + " bytes, expected " +
                                 std::to_string(expected) + " for N=" + std::to_string(rows) +
                                 ", D=" + std::to_string(cols));
    }

    Matrix m = allocate_matrix<double>(rows, cols);
    const std::size_t count = rows * cols;
    if (std::fread(m.data.get(), sizeof(double), count, f) != count) {
        throw std::runtime_error(path + ": read error");
    }
    return m;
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
