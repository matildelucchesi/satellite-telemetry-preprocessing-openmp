#include "covariance.hpp"

#include <algorithm>

namespace {

Matrix zero_matrix(std::size_t rows, std::size_t cols) {
    Matrix C = allocate_matrix<double>(rows, cols);
    std::fill(C.data.get(), C.data.get() + rows * cols, 0.0);
    return C;
}

// Add the contribution of one row to the upper triangle of C (naive version).
inline void add_row(const double* __restrict row, double* __restrict c, std::size_t D) {
    for (std::size_t j = 0; j < D; ++j) {
        const double zj = row[j];
        double* __restrict cj = c + j * D;   // row j of C
        for (std::size_t k = j; k < D; ++k) {   // upper triangle only
            cj[k] += zj * row[k];
        }
    }
}

// Blocked kernel, shared by the blocked sequential version and all parallel versions.
// Adds the contribution of `nrows` consecutive rows r (nrows <= kCovRowBlock) to rows
// j0 .. j1-1 of the upper triangle of C.
// With a full block, kCovRowBlock rows are processed together: each element of C is loaded
// and stored once every kCovRowBlock multiply-adds.
inline void add_block(const double* __restrict r, std::size_t nrows, double* __restrict c,
                      std::size_t D, std::size_t j0, std::size_t j1) {
    constexpr std::size_t R = kCovRowBlock;
    if (nrows == R) {
        for (std::size_t j = j0; j < j1; ++j) {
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
    } else {   // leftover rows at the end of Z (N not a multiple of R): one row at a time
        for (std::size_t q = 0; q < nrows; ++q) {
            const double* __restrict row = r + q * D;
            for (std::size_t j = j0; j < j1; ++j) {
                const double zj = row[j];
                double* __restrict cj = c + j * D;
                for (std::size_t k = j; k < D; ++k) {
                    cj[k] += zj * row[k];
                }
            }
        }
    }
}

// Rows in block b: kCovRowBlock, except possibly the last block.
inline std::size_t block_rows(std::size_t b, std::size_t N) {
    return std::min(kCovRowBlock, N - b * kCovRowBlock);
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
    const std::size_t N = Z.rows;
    const std::size_t D = Z.cols;
    const std::size_t nblocks = (N + kCovRowBlock - 1) / kCovRowBlock;
    Matrix C = zero_matrix(D, D);
    const double* __restrict z = Z.data.get();
    double* __restrict c = C.data.get();

    for (std::size_t b = 0; b < nblocks; ++b) {
        add_block(z + b * kCovRowBlock * D, block_rows(b, N), c, D, 0, D);
    }
    finish(C, N);
    return C;
}

Matrix covariance_par_critical(const Matrix& Z) {
    const std::size_t N = Z.rows;
    const std::size_t D = Z.cols;
    const std::size_t nblocks = (N + kCovRowBlock - 1) / kCovRowBlock;
    Matrix C = zero_matrix(D, D);
    const double* __restrict z = Z.data.get();
    double* c = C.data.get();

    #pragma omp parallel
    {
        // private matrix, allocated and zeroed by this thread (first touch by its owner)
        Matrix local = zero_matrix(D, D);
        double* __restrict l = local.data.get();

        #pragma omp for schedule(runtime) nowait
        for (std::size_t b = 0; b < nblocks; ++b) {
            add_block(z + b * kCovRowBlock * D, block_rows(b, N), l, D, 0, D);
        }

        // one thread at a time adds its upper triangle to the shared result
        #pragma omp critical
        for (std::size_t j = 0; j < D; ++j) {
            for (std::size_t k = j; k < D; ++k) {
                c[j * D + k] += l[j * D + k];
            }
        }
    }
    finish(C, N);
    return C;
}

Matrix covariance_par_reduction(const Matrix& Z) {
    const std::size_t N = Z.rows;
    const std::size_t D = Z.cols;
    const std::size_t DD = D * D;
    const std::size_t nblocks = (N + kCovRowBlock - 1) / kCovRowBlock;
    Matrix C = zero_matrix(D, D);
    const double* __restrict z = Z.data.get();
    double* c = C.data.get();

    // private copy of the whole D x D matrix for every thread, combined by the runtime
    #pragma omp parallel for schedule(runtime) reduction(+ : c[:DD])
    for (std::size_t b = 0; b < nblocks; ++b) {
        add_block(z + b * kCovRowBlock * D, block_rows(b, N), c, D, 0, D);
    }
    finish(C, N);
    return C;
}

Matrix covariance_par_atomic(const Matrix& Z) {
    constexpr std::size_t R = kCovRowBlock;
    const std::size_t N = Z.rows;
    const std::size_t D = Z.cols;
    const std::size_t nblocks = (N + R - 1) / R;
    Matrix C = zero_matrix(D, D);
    const double* __restrict z = Z.data.get();
    double* c = C.data.get();

    #pragma omp parallel for schedule(runtime)
    for (std::size_t b = 0; b < nblocks; ++b) {
        const double* __restrict r = z + b * R * D;
        const std::size_t nrows = block_rows(b, N);
        for (std::size_t j = 0; j < D; ++j) {
            for (std::size_t k = j; k < D; ++k) {
                double s = 0.0;   // contribution of this block, computed privately ...
                for (std::size_t q = 0; q < nrows; ++q) {
                    s += r[q * D + j] * r[q * D + k];
                }
                #pragma omp atomic   // ... then added to the shared element atomically
                c[j * D + k] += s;
            }
        }
    }
    finish(C, N);
    return C;
}

Matrix covariance_par_cols(const Matrix& Z) {
    const std::size_t N = Z.rows;
    const std::size_t D = Z.cols;
    Matrix C = zero_matrix(D, D);
    const double* __restrict z = Z.data.get();
    double* __restrict c = C.data.get();

    #pragma omp parallel
    for (std::size_t t0 = 0; t0 < N; t0 += kCovTileRows) {   // every thread walks all tiles
        const std::size_t t1 = std::min(N, t0 + kCovTileRows);
        // rows j of C shared among threads; the implicit barrier at the end of the omp for
        // keeps all threads on the same tile (and, with dynamic schedules, guarantees that two
        // threads never update the same row j at the same time)
        #pragma omp for schedule(runtime)
        for (std::size_t j = 0; j < D; ++j) {
            for (std::size_t i = t0; i < t1; i += kCovRowBlock) {
                add_block(z + i * D, std::min(kCovRowBlock, t1 - i), c, D, j, j + 1);
            }
        }
    }
    finish(C, N);
    return C;
}
