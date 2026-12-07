// Stage 3a: covariance matrix of the normalized data.
//
// Input: Z, the z-score of the data (stage 2), so every column already has mean 0. Then
//     C = Z^T Z / N        (D x D, population covariance, divides by N like the std)
// and, since every column also has std 1, C is the correlation matrix of the sensors:
// C[j][k] says how much sensors j and k vary together (1 = together, -1 = opposite, 0 = no link).
//
// C is symmetric (C[j][k] == C[k][j]): only the upper triangle (k >= j) is computed, then copied.
#pragma once

#include <cstddef>

#include "matrix.hpp"

// Number of rows of Z processed together by the blocked version.
constexpr std::size_t kCovRowBlock = 4;

// Rows of Z per tile in covariance_par_cols (256 rows x 500 columns x 8 bytes = 1 MB).
constexpr std::size_t kCovTileRows = 256;

// Row by row: for each row z, C += z z^T (a "rank-1 update"). Z is read once, in order.
// Every multiply-add loads and stores one element of C.
Matrix covariance_naive_seq(const Matrix& Z);

// Blocked over rows: kCovRowBlock rows are processed together, so each element of C is
// loaded and stored once every kCovRowBlock multiply-adds instead of at every one
// (C[j][k] += z0[j] z0[k] + z1[j] z1[k] + z2[j] z2[k] + z3[j] z3[k]).
Matrix covariance_blocked_seq(const Matrix& Z);

// ---------------------------------------------------------------------------------------------
// Parallel versions (OpenMP + SIMD), all built on the blocked kernel.
//
// Split the ROWS of Z among threads (omp for schedule(runtime) over blocks of kCovRowBlock rows).
// Every thread then adds into every element of C, so the partial results must be combined:
//   critical   each thread has a private D x D matrix, added to the shared C inside a critical
//              section at the end (T additions of D x D)
//   reduction  reduction(+ : c[:D*D]): the same idea, private copies managed by the runtime
//   atomic     one shared C, every update of an element is atomic (deliberately slow: about
//              N / kCovRowBlock * D * D / 2 atomic operations)
Matrix covariance_par_critical(const Matrix& Z);
Matrix covariance_par_reduction(const Matrix& Z);
Matrix covariance_par_atomic(const Matrix& Z);

// Split the ROWS OF C (index j) among threads instead: each element of C has a single owner,
// so no combination and no synchronisation on C are needed. Z is processed in tiles of
// kCovTileRows rows: all threads work on the same tile (shared in the cache), then wait for each
// other at the end of the tile. Row j of the upper triangle has D - j elements, so the work per
// j decreases: with schedule(static) the first thread gets the most work -> load imbalance;
// this is the version used to compare schedules (OMP_SCHEDULE).
Matrix covariance_par_cols(const Matrix& Z);
