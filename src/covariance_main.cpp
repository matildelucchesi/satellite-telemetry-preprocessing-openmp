// Stage 3a driver: load a matrix, run stages 1-2 (statistics, z-score), then compute the
// covariance with the simple and the blocked algorithm, timing only the covariance.
//
// Usage: covariance <matrix file> [results file]
// The results file holds the D x D covariance (blocked version) for scripts/validate_covariance.py.
#include <chrono>
#include <cmath>
#include <cstdio>
#include <exception>

#include "covariance.hpp"
#include "matrix.hpp"
#include "normalize.hpp"
#include "stats.hpp"

namespace {

double seconds_since(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

double max_abs_diff(const Matrix& A, const Matrix& B) {
    double m = 0.0;
    for (std::size_t k = 0; k < A.rows * A.cols; ++k) {
        m = std::fmax(m, std::fabs(A.data[k] - B.data[k]));
    }
    return m;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 2 && argc != 3) {
        std::fprintf(stderr, "usage: %s <matrix file> [results file]\n", argv[0]);
        return 2;
    }
    try {
        const Matrix X = load_matrix(argv[1]);
        Matrix Z = allocate_matrix<double>(X.rows, X.cols);
        zscore_seq(X, stats_two_pass_corrected_seq(X), Z);   // stages 1-2, not timed here

        const double N = static_cast<double>(Z.rows);
        const double D = static_cast<double>(Z.cols);
        const double flops = N * D * (D + 1.0);   // upper triangle: D(D+1)/2 multiply-adds per row

        Matrix C_naive, C_blocked;
        double t_naive[2], t_blocked[2];
        for (int r = 0; r < 2; ++r) {   // second run: warm caches, as a first sanity check
            auto t0 = std::chrono::steady_clock::now();
            C_naive = covariance_naive_seq(Z);
            t_naive[r] = seconds_since(t0);
            t0 = std::chrono::steady_clock::now();
            C_blocked = covariance_blocked_seq(Z);
            t_blocked[r] = seconds_since(t0);
        }

        std::printf("N=%zu D=%zu  (%.2f GFLOP per covariance)\n", Z.rows, Z.cols, flops * 1e-9);
        std::printf("  naive                          %.3f s  %.3f s   %.2f GFLOP/s\n",
                    t_naive[0], t_naive[1], flops / t_naive[1] * 1e-9);
        std::printf("  blocked (%zu rows at a time)     %.3f s  %.3f s   %.2f GFLOP/s\n", kCovRowBlock,
                    t_blocked[0], t_blocked[1], flops / t_blocked[1] * 1e-9);
        std::printf("  max |naive - blocked| = %.1e\n", max_abs_diff(C_naive, C_blocked));

        if (argc == 3) {
            save_matrix(argv[2], C_blocked.data.get(), C_blocked.rows, C_blocked.cols);
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
    return 0;
}
