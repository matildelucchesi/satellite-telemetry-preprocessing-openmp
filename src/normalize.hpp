// Stage 2: normalization of every column, using the statistics of stage 1.
//   z-score:  z = (x - mean) / std          -> each column gets mean 0, std 1
//   min-max:  m = (x - min) / (max - min)   -> each column goes into [0, 1]
//
// Constant columns (std == 0, max == min) would give 0/0 = NaN. As in scikit-learn
// (StandardScaler, MinMaxScaler) their output is 0. This is obtained without any test
// inside the loop: the inverse scale of those columns is set to 0 before the loop.
#pragma once

#include "matrix.hpp"
#include "stats.hpp"

// Out-of-place: X is read, the result is written to out (same size, already allocated).
void zscore_seq(const Matrix& X, const ColumnStats& s, Matrix& out);
void minmax_seq(const Matrix& X, const ColumnStats& s, Matrix& out);
