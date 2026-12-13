// Layout experiment: the same per-column statistics (corrected two-pass, as in stats.hpp) with
// different memory layouts and scan orders.
//
// Our table is stored row-major: row i (one time instant, all D sensors) is contiguous. This is
// the "array of structures" (AoS) layout: an array of records, one record per time instant.
// The alternative is column-major: column j (one sensor, all N instants) is contiguous, i.e. the
// "structure of arrays" (SoA) layout: one array per sensor.
//
//   rows      row-major data, scanned row by row (the pipeline version: stats.cpp)
//   bycols    row-major data, scanned column by column: consecutive values of a column are
//             D doubles apart in memory (stride D), so each one is in a different cache line
//   colmajor  column-major copy of the data (the transpose), scanned column by column:
//             every column is contiguous
//
// Column-by-column versions need no reduction in parallel: each thread owns whole columns
// (omp for over j, schedule(runtime)), and each column is processed exactly as in sequential.
#pragma once

#include "matrix.hpp"
#include "stats.hpp"

// Column-major copy of X: result has D rows of N values (row j of the result = column j of X).
// Parallel over blocks of rows of X.
Matrix to_column_major(const Matrix& X);

ColumnStats stats_bycols_seq(const Matrix& X);
ColumnStats stats_bycols_par(const Matrix& X);

// XT is the column-major copy (D x N) made by to_column_major.
ColumnStats stats_colmajor_seq(const Matrix& XT);
ColumnStats stats_colmajor_par(const Matrix& XT);
