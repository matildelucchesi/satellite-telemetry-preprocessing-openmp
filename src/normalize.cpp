#include "normalize.hpp"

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
void affine_columns(const Matrix& X, const std::vector<double>& offset_v,
                    const std::vector<double>& scale_v, Matrix& out) {
    const std::size_t N = X.rows;
    const std::size_t D = X.cols;
    const double* __restrict x = X.data.get();
    double* __restrict y = out.data.get();
    const double* __restrict offset = offset_v.data();
    const double* __restrict scale = scale_v.data();

    for (std::size_t i = 0; i < N; ++i) {
        const double* __restrict row_in = x + i * D;
        double* __restrict row_out = y + i * D;
        for (std::size_t j = 0; j < D; ++j) {
            row_out[j] = (row_in[j] - offset[j]) * scale[j];
        }
    }
}

}  // namespace

void zscore_seq(const Matrix& X, const ColumnStats& s, Matrix& out) {
    check_sizes(X, s, out);
    // one division per column here, then only multiplications in the loop;
    // constant column (std == 0): scale 0, so the output is exactly 0
    std::vector<double> inv_std(X.cols);
    for (std::size_t j = 0; j < X.cols; ++j) {
        inv_std[j] = s.std[j] > 0.0 ? 1.0 / s.std[j] : 0.0;
    }
    affine_columns(X, s.mean, inv_std, out);
}

void minmax_seq(const Matrix& X, const ColumnStats& s, Matrix& out) {
    check_sizes(X, s, out);
    std::vector<double> inv_range(X.cols);
    for (std::size_t j = 0; j < X.cols; ++j) {
        const double range = s.max[j] - s.min[j];
        inv_range[j] = range > 0.0 ? 1.0 / range : 0.0;
    }
    affine_columns(X, s.min, inv_range, out);
}
