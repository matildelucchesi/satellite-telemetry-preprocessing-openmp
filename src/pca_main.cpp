// Whole sequential pipeline: statistics -> z-score -> covariance -> power iteration -> projection.
// Every stage is timed separately (compute only); the input is loaded before any timing.
//
// Usage: pca <matrix file> [output prefix]
// With a prefix, writes <prefix>_pc1.bin (1 x (D+1): eigenvector, then eigenvalue) and
// <prefix>_proj.bin (N x 1: projection) for scripts/validate_pca.py.
#include <chrono>
#include <cstdio>
#include <exception>
#include <string>
#include <vector>

#include "covariance.hpp"
#include "matrix.hpp"
#include "normalize.hpp"
#include "pca.hpp"
#include "stats.hpp"

namespace {

using Clock = std::chrono::steady_clock;

double seconds_since(Clock::time_point t0) {
    return std::chrono::duration<double>(Clock::now() - t0).count();
}

constexpr double kTol = 1e-12;
constexpr int kMaxIter = 1000;

}  // namespace

int main(int argc, char** argv) {
    if (argc != 2 && argc != 3) {
        std::fprintf(stderr, "usage: %s <matrix file> [output prefix]\n", argv[0]);
        return 2;
    }
    try {
        const Matrix X = load_matrix(argv[1]);                 // I/O: not timed
        Matrix Z = allocate_matrix<double>(X.rows, X.cols);
        std::vector<double> proj(X.rows);                      // allocated (and zeroed) before timing

        auto t0 = Clock::now();
        const ColumnStats s = stats_two_pass_corrected_seq(X);
        const double t_stats = seconds_since(t0);

        t0 = Clock::now();
        zscore_seq(X, s, Z);
        const double t_zscore = seconds_since(t0);

        t0 = Clock::now();
        const Matrix C = covariance_blocked_seq(Z);
        const double t_cov = seconds_since(t0);

        t0 = Clock::now();
        const PowerResult pc = power_iteration_seq(C, kTol, kMaxIter);
        const double t_power = seconds_since(t0);

        t0 = Clock::now();
        project_seq(Z, pc.v, proj);
        const double t_proj = seconds_since(t0);

        const double total = t_stats + t_zscore + t_cov + t_power + t_proj;
        std::printf("N=%zu D=%zu  (single run; z-score includes the first touch of Z)\n", X.rows, X.cols);
        std::printf("  1  statistics (corrected two-pass)  %9.6f s  %5.1f %%\n", t_stats, 100 * t_stats / total);
        std::printf("  2  z-score                          %9.6f s  %5.1f %%\n", t_zscore, 100 * t_zscore / total);
        std::printf("  3a covariance (blocked)             %9.6f s  %5.1f %%\n", t_cov, 100 * t_cov / total);
        std::printf("  3b power iteration (%3d iterations) %9.6f s  %5.1f %%\n", pc.iterations, t_power,
                    100 * t_power / total);
        std::printf("  3c projection                       %9.6f s  %5.1f %%\n", t_proj, 100 * t_proj / total);
        std::printf("     total                            %9.6f s\n", total);
        std::printf("  lambda1 = %.12f   last change %.1e\n", pc.lambda, pc.change);

        if (argc == 3) {
            const std::string prefix = argv[2];
            std::vector<double> pc1(pc.v);
            pc1.push_back(pc.lambda);
            save_matrix(prefix + "_pc1.bin", pc1.data(), 1, pc1.size());
            save_matrix(prefix + "_proj.bin", proj.data(), proj.size(), 1);
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
    return 0;
}
