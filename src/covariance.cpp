#include "covariance.hpp"

#include <algorithm>

namespace {

Matrix zero_matrix(std::size_t rows, std::size_t cols) {
    Matrix C = allocate_matrix<double>(rows, cols);
    std::fill(C.data.get(), C.data.get() + rows * cols, 0.0);
    return C;
}

// Add the contribution of one row to the upper triangle of C (used by both versions).
inline void add_row(const double* __restrict row, double* __restrict c, std::size_t D) {
    for (std::size_t j = 0; j < D; ++j) {
        const double zj = row[j];
        double* __restrict cj = c + j * D;   // row j of C
        for (std::size_t k = j; k < D; ++k) {   // upper triangle only
            cj[k] += zj * row[k];
        }
    }
}

// Divide the upper triangle by N and copy it into the lower triangle.
void finish(Matrix& C, std::size_t N) {
    const std::size_t D = C.cols;
    const double inv_n = 1.0 / static_cast<double>(N);
    for (std::size_t j = 0; j < D; ++j) {
        for (std::size_t k = j; k < D; ++k) {
            const double v = C.at(j, k) * inv_n;
            C.at(j, k) = v;
            C.at(k, j) = v;
        }
    }
}

}  // namespace

Matrix covariance_naive_seq(const Matrix& Z) {
    const std::size_t N = Z.rows;
    const std::size_t D = Z.cols;
    Matrix C = zero_matrix(D, D);
    const double* __restrict z = Z.data.get();
    double* __restrict c = C.data.get();

    for (std::size_t i = 0; i < N; ++i) {
        add_row(z + i * D, c, D);
    }
    finish(C, N);
    return C;
}

Matrix covariance_blocked_seq(const Matrix& Z) {
    constexpr std::size_t R = kCovRowBlock;
    const std::size_t N = Z.rows;
    const std::size_t D = Z.cols;
    Matrix C = zero_matrix(D, D);
    const double* __restrict z = Z.data.get();
    double* __restrict c = C.data.get();

    std::size_t i = 0;
    for (; i + R <= N; i += R) {
        const double* __restrict r = z + i * D;   // R consecutive rows: r[q * D + k]
        for (std::size_t j = 0; j < D; ++j) {
            double a[R];                            // the R values of column j (kept in registers)
            for (std::size_t q = 0; q < R; ++q) {
                a[q] = r[q * D + j];
            }
            double* __restrict cj = c + j * D;
            for (std::size_t k = j; k < D; ++k) {
                double s = cj[k];                   // one load of C ...
                for (std::size_t q = 0; q < R; ++q) {
                    s += a[q] * r[q * D + k];       // ... R multiply-adds ...
                }
                cj[k] = s;                          // ... one store
            }
        }
    }
    for (; i < N; ++i) {   // leftover rows when N is not a multiple of R
        add_row(z + i * D, c, D);
    }
    finish(C, N);
    return C;
}
