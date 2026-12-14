#include "layout.hpp"
#include "simd.hpp"

#include <algorithm>
#include <cmath>

namespace {

struct OneColumn {
    double mean, std, min, max;
};

// Corrected two-pass statistics of ONE column: n values, `stride` doubles apart.
// Same formulas as stats_two_pass_corrected_seq, but plain sums in pass 2 (no Kahan): this file
// only compares memory layouts, on the synthetic data. The column is read twice.
// Contiguous = true (stride 1) lets the compiler use plain vector loads.
template <bool Contiguous>
OneColumn column_stats(const double* __restrict col, std::size_t n, std::size_t stride) {
    const std::size_t step = Contiguous ? 1 : stride;
    double s = 0.0;
    double lo = col[0];
    double hi = col[0];
    OMP_SIMD_WITH(reduction(+ : s) reduction(min : lo) reduction(max : hi))
    for (std::size_t i = 0; i < n; ++i) {
        const double v = col[i * step];
        s += v;
        lo = v < lo ? v : lo;
        hi = v > hi ? v : hi;
    }
    const double inv_n = 1.0 / double(n);
    const double mean = s * inv_n;

    double q = 0.0;
    double c = 0.0;
    OMP_SIMD_REDUCTION(+ : q, c)
    for (std::size_t i = 0; i < n; ++i) {
        const double d = col[i * step] - mean;
        q += d * d;
        c += d;
    }
    double ss = q - c * c * inv_n;
    ss = ss > 0.0 ? ss : 0.0;
    return {mean + c * inv_n, std::sqrt(ss * inv_n), lo, hi};
}

ColumnStats empty_stats(std::size_t D) {
    ColumnStats r;
    r.mean.resize(D);
    r.std.resize(D);
    r.min.resize(D);
    r.max.resize(D);
    return r;
}

void store(ColumnStats& r, std::size_t j, const OneColumn& c) {
    r.mean[j] = c.mean;
    r.std[j] = c.std;
    r.min[j] = c.min;
    r.max[j] = c.max;
}

}  // namespace

Matrix to_column_major(const Matrix& X) {
    const std::size_t N = X.rows;
    const std::size_t D = X.cols;
    Matrix XT = allocate_matrix<double>(D, N);
    const double* __restrict x = X.data.get();
    double* __restrict xt = XT.data.get();
    // blocks of 64 rows: the 64 x D block of X is read once and stays in cache while its
    // values are written to D different columns of XT
    constexpr std::size_t B = 64;
    #pragma omp parallel for schedule(static)
    for (std::size_t i0 = 0; i0 < N; i0 += B) {
        const std::size_t i1 = std::min(N, i0 + B);
        for (std::size_t j = 0; j < D; ++j) {
            for (std::size_t i = i0; i < i1; ++i) {
                xt[j * N + i] = x[i * D + j];
            }
        }
    }
    return XT;
}

ColumnStats stats_bycols_seq(const Matrix& X) {
    const std::size_t D = X.cols;
    ColumnStats r = empty_stats(D);
    for (std::size_t j = 0; j < D; ++j) {
        store(r, j, column_stats<false>(X.data.get() + j, X.rows, D));
    }
    return r;
}

ColumnStats stats_bycols_par(const Matrix& X) {
    const std::size_t D = X.cols;
    ColumnStats r = empty_stats(D);
    #pragma omp parallel for schedule(runtime)
    for (std::size_t j = 0; j < D; ++j) {
        store(r, j, column_stats<false>(X.data.get() + j, X.rows, D));
    }
    return r;
}

ColumnStats stats_colmajor_seq(const Matrix& XT) {
    const std::size_t D = XT.rows;
    const std::size_t N = XT.cols;
    ColumnStats r = empty_stats(D);
    for (std::size_t j = 0; j < D; ++j) {
        store(r, j, column_stats<true>(XT.data.get() + j * N, N, 1));
    }
    return r;
}

ColumnStats stats_colmajor_par(const Matrix& XT) {
    const std::size_t D = XT.rows;
    const std::size_t N = XT.cols;
    ColumnStats r = empty_stats(D);
    #pragma omp parallel for schedule(runtime)
    for (std::size_t j = 0; j < D; ++j) {
        store(r, j, column_stats<true>(XT.data.get() + j * N, N, 1));
    }
    return r;
}
