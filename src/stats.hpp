// Stage 1: per-column statistics (mean, standard deviation, min, max).
//
// Template parameters (used for the float-vs-double experiment):
//   T    type of the stored data        (double for the pipeline, float for the experiment)
//   Acc  type of the accumulators       (defaults to T)
// Instantiated for <double, double>, <float, float> and <float, double>.
#pragma once

#include <vector>

#include "matrix.hpp"

struct ColumnStats {
    std::vector<double> mean;   // D values (converted to double at the end, whatever Acc is)
    std::vector<double> std;    // population standard deviation (divides by N)
    std::vector<double> min;
    std::vector<double> max;
};

// Two-pass variance; the matrix is scanned row by row (row-major).
//   pass 1: sum, min, max        -> mean
//   pass 2: sum of (x - mean)^2  -> std
template <typename T, typename Acc = T>
ColumnStats stats_two_pass_seq(const MatrixT<T>& X);

// Corrected two-pass (method used by the pipeline): pass 2 also sums c = sum of (x - mean),
// the leftover rounding error of the mean, and corrects mean and variance with it:
//   mean += c / N;   var = (sum of (x - mean)^2 - c^2 / N) / N
// The two sums of pass 2 use Kahan (compensated) summation: on resampled data with long runs of
// identical values the plain sums lost ~1e-11 (see stats.cpp). Cost: a few additions per element.
template <typename T, typename Acc = T>
ColumnStats stats_two_pass_corrected_seq(const MatrixT<T>& X);

// Welford's one-pass algorithm; the matrix is scanned row by row.
//   after row i (n = i + 1 values seen):
//     delta = x - mean;  mean += delta / n;  M2 += delta * (x - mean)
//   std = sqrt(M2 / N)
template <typename T, typename Acc = T>
ColumnStats stats_welford_seq(const MatrixT<T>& X);

// ---------------------------------------------------------------------------------------------
// Parallel versions (OpenMP + SIMD), double data and double accumulators only.

// Parallel corrected two-pass, same formulas as stats_two_pass_corrected_seq.
// Rows are split among threads (omp for, schedule(runtime) -> chosen with OMP_SCHEDULE);
// columns are processed with SIMD instructions inside each row.
// Per-column sums, min and max are OpenMP array reductions: every thread accumulates its rows
// into private copies of the D-element arrays, the runtime combines the copies at the end.
// The summation order differs from the sequential one, so results can differ in the last digits.
ColumnStats stats_two_pass_corrected_par(const Matrix& X);
