// Stage 2: normalization of every column, using the statistics of stage 1.
//   z-score:  z = (x - mean) / std          -> each column gets mean 0, std 1
//   min-max:  m = (x - min) / (max - min)   -> each column goes into [0, 1]
//
// Constant columns would give 0/0 = NaN (or, with rounding, a huge value). Their output is 0,
// as in scikit-learn. z-score: a column is constant when its variance is below the rounding
// error bound of the two-pass algorithm (same test as scikit-learn's StandardScaler, see
// normalize.cpp); min-max: when max == min (exact, min and max are not rounded). This is obtained
// without any test inside the loop: the inverse scale of those columns is set to 0 before the loop.
#pragma once

#include "matrix.hpp"
#include "stats.hpp"

// Out-of-place: X is read, the result is written to out (same size, already allocated).
void zscore_seq(const Matrix& X, const ColumnStats& s, Matrix& out);
void minmax_seq(const Matrix& X, const ColumnStats& s, Matrix& out);

// Parallel versions (OpenMP + SIMD): rows shared among threads (omp for schedule(runtime)),
// columns of each row processed with SIMD instructions. Every output element is computed by
// exactly the same operations as in the sequential version, only by a different thread, and no
// partial results are combined: the output is bit-for-bit identical to the sequential one.
void zscore_par(const Matrix& X, const ColumnStats& s, Matrix& out);
void minmax_par(const Matrix& X, const ColumnStats& s, Matrix& out);

// In-place z-score: X itself becomes Z (each element is read, then overwritten). Used when an
// input and an output matrix do not both fit in memory (ESA data: 9 GB each, ~15 GiB of RAM).
// Same operations as the out-of-place versions, so the result is bit-for-bit the same.
void zscore_inplace_seq(Matrix& X, const ColumnStats& s);
void zscore_inplace_par(Matrix& X, const ColumnStats& s);
