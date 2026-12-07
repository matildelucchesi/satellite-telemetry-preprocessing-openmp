// Stage 3b-3c: first principal component (power iteration) and PCA projection.
//
// Power iteration finds the eigenvector of C with the largest eigenvalue (the "dominant
// direction" of variation of the sensors):
//     start from a vector v (length 1)
//     repeat:  w = C v;   v = w / ||w||
// Each step multiplies by C, which stretches the component along the dominant eigenvector
// lambda1 times and the others only lambda2, lambda3, ... times: after k steps the others have
// shrunk by (lambda2 / lambda1)^k, so v turns towards the dominant eigenvector.
//
// Projection: p[i] = z_i . v  for every row i: one number per time instant, the "amount" of the
// dominant mode at that instant (for the synthetic data, the hidden orbital signal).
#pragma once

#include <cstddef>
#include <vector>

#include "matrix.hpp"

struct PowerResult {
    std::vector<double> v;    // dominant eigenvector, length 1, sign fixed (see .cpp)
    double lambda = 0.0;      // its eigenvalue (Rayleigh quotient v^T C v)
    int iterations = 0;       // matrix-vector products performed
    double change = 0.0;      // ||v_k - v_(k-1)|| at the last step
};

// Stops when ||v_k - v_(k-1)|| <= tol or after max_iter steps.
PowerResult power_iteration_seq(const Matrix& C, double tol, int max_iter);

// p[i] = sum_j Z[i][j] * v[j], for i = 0..N-1. out must have N elements.
void project_seq(const Matrix& Z, const std::vector<double>& v, std::vector<double>& out);

// Parallel versions (OpenMP + SIMD).
// Power iteration: a single parallel region for all steps; in each step the matrix-vector
// product, the norm (reduction) and the normalisation are omp for loops separated by their
// implicit barriers. With D = 100-500 the work per step is tiny (D^2 multiply-adds), so the
// barriers can cost as much as the work: little or no speedup is expected.
PowerResult power_iteration_par(const Matrix& C, double tol, int max_iter);

// Projection: rows of Z shared among threads (omp for schedule(runtime)); result identical to
// the sequential version.
void project_par(const Matrix& Z, const std::vector<double>& v, std::vector<double>& out);
