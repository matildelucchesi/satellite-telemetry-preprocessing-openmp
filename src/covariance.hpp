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

// Row by row: for each row z, C += z z^T (a "rank-1 update"). Z is read once, in order.
// Every multiply-add loads and stores one element of C.
Matrix covariance_naive_seq(const Matrix& Z);

// Blocked over rows: kCovRowBlock rows are processed together, so each element of C is
// loaded and stored once every kCovRowBlock multiply-adds instead of at every one
// (C[j][k] += z0[j] z0[k] + z1[j] z1[k] + z2[j] z2[k] + z3[j] z3[k]).
Matrix covariance_blocked_seq(const Matrix& Z);
