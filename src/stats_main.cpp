// Stage 1 driver: load a matrix, compute per-column statistics, report the time,
// and optionally save the results for validation against NumPy.
//
// Usage: stats <matrix file> [results file]
// The results file is a 4 x D matrix: rows are mean, std, min, max.
#include <chrono>
#include <cstdio>
#include <exception>
#include <vector>

#include "matrix.hpp"
#include "stats.hpp"

int main(int argc, char** argv) {
    if (argc != 2 && argc != 3) {
        std::fprintf(stderr, "usage: %s <matrix file> [results file]\n", argv[0]);
        return 2;
    }
    try {
        const Matrix X = load_matrix(argv[1]);   // I/O: outside the timed region

        const auto t0 = std::chrono::steady_clock::now();
        const ColumnStats s = stats_two_pass_corrected_seq(X);
        const auto t1 = std::chrono::steady_clock::now();
        const double seconds = std::chrono::duration<double>(t1 - t0).count();

        std::printf("N=%zu D=%zu  stats_two_pass_corrected_seq: %.4f s\n", X.rows, X.cols, seconds);

        if (argc == 3) {
            const std::size_t D = X.cols;
            std::vector<double> out(4 * D);
            for (std::size_t j = 0; j < D; ++j) {
                out[0 * D + j] = s.mean[j];
                out[1 * D + j] = s.std[j];
                out[2 * D + j] = s.min[j];
                out[3 * D + j] = s.max[j];
            }
            save_matrix(argv[2], out.data(), 4, D);
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
    return 0;
}
