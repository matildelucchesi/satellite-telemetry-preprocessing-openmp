#include "normalize.hpp"
#include "simd.hpp"

#include <stdexcept>
#include <vector>

namespace {

void check_sizes(const Matrix& X, const ColumnStats& s, const Matrix& out) {
    if (out.rows != X.rows || out.cols != X.cols || s.mean.size() != X.cols) {
        throw std::invalid_argument("normalize: sizes of input, statistics and output do not match");
    }
}

// Shared loop of both normalizations: out = (x - offset) * scale, column by column.
// Row-major scan: outer loop on rows, inner loop on the D contiguous columns.
// Parallel = false: sequential; Parallel = true: rows shared among threads.
template <bool Parallel>
void affine_columns(const Matrix& X, const std::vector<double>& offset_v,
                    const std::vector<double>& scale_v, Matrix& out) {
    const std::size_t N = X.rows;
    const std::size_t D = X.cols;
    const double* __restrict x = X.data.get();
    double* __restrict y = out.data.get();
    const double* __restrict offset = offset_v.data();
    const double* __restrict scale = scale_v.data();

    // one row: D contiguous elements, SIMD instructions
    const auto do_row = [=](std::size_t i) {
        const double* __restrict row_in = x + i * D;
        double* __restrict row_out = y + i * D;
        OMP_SIMD
        for (std::size_t j = 0; j < D; ++j) {
            row_out[j] = (row_in[j] - offset[j]) * scale[j];
        }
    };

    if constexpr (Parallel) {
        // every row is independent: no reduction, no synchronisation inside the loop
        #pragma omp parallel for schedule(runtime)
        for (std::size_t i = 0; i < N; ++i) {
            do_row(i);
        }
    } else {
        // plain loop, no OpenMP runtime involved: the sequential baseline
        for (std::size_t i = 0; i < N; ++i) {
            do_row(i);
        }
    }
}

// In-place variant: one pointer, read and written. A separate function instead of calling
// affine_columns(X, ..., X): there the input and output pointers are __restrict (promise: they
// never overlap), and passing the same matrix twice would break that promise (undefined behavior).
template <bool Parallel>
void affine_columns_inplace(Matrix& X, const std::vector<double>& offset_v, const std::vector<double>& scale_v) {
    const std::size_t N = X.rows;
    const std::size_t D = X.cols;
    double* __restrict x = X.data.get();
    const double* __restrict offset = offset_v.data();
    const double* __restrict scale = scale_v.data();

    const auto do_row = [=](std::size_t i) {
        double* __restrict row = x + i * D;
        OMP_SIMD
        for (std::size_t j = 0; j < D; ++j) {
            row[j] = (row[j] - offset[j]) * scale[j];
        }
    };

    if constexpr (Parallel) {
        #pragma omp parallel for schedule(runtime)
        for (std::size_t i = 0; i < N; ++i) {
            do_row(i);
        }
    } else {
        for (std::size_t i = 0; i < N; ++i) {
            do_row(i);
        }
    }
}

// Inverse scale of each column: 1 / width, or 0 for a constant column (width == 0),
// so that constant columns become exactly 0 without a test inside the loop.
std::vector<double> inverse_or_zero(const std::vector<double>& width) {
    std::vector<double> inv(width.size());
    for (std::size_t j = 0; j < width.size(); ++j) {
        inv[j] = width[j] > 0.0 ? 1.0 / width[j] : 0.0;
    }
    return inv;
}

template <bool Parallel>
void zscore_impl(const Matrix& X, const ColumnStats& s, Matrix& out) {
    check_sizes(X, s, out);
    // one division per column here, then only multiplications in the loop
    affine_columns<Parallel>(X, s.mean, inverse_or_zero(s.std), out);
}

template <bool Parallel>
void minmax_impl(const Matrix& X, const ColumnStats& s, Matrix& out) {
    check_sizes(X, s, out);
    std::vector<double> range(X.cols);
    for (std::size_t j = 0; j < X.cols; ++j) {
        range[j] = s.max[j] - s.min[j];
    }
    affine_columns<Parallel>(X, s.min, inverse_or_zero(range), out);
}

}  // namespace

void zscore_seq(const Matrix& X, const ColumnStats& s, Matrix& out) { zscore_impl<false>(X, s, out); }
void minmax_seq(const Matrix& X, const ColumnStats& s, Matrix& out) { minmax_impl<false>(X, s, out); }
void zscore_par(const Matrix& X, const ColumnStats& s, Matrix& out) { zscore_impl<true>(X, s, out); }
void minmax_par(const Matrix& X, const ColumnStats& s, Matrix& out) { minmax_impl<true>(X, s, out); }
void zscore_inplace_seq(Matrix& X, const ColumnStats& s) {
    check_sizes(X, s, X);
    affine_columns_inplace<false>(X, s.mean, inverse_or_zero(s.std));
}
void zscore_inplace_par(Matrix& X, const ColumnStats& s) {
    check_sizes(X, s, X);
    affine_columns_inplace<true>(X, s.mean, inverse_or_zero(s.std));
}
