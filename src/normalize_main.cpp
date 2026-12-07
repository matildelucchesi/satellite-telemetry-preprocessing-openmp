// Stage 2 driver: load a matrix, compute the statistics (stage 1), then the z-score and
// min-max normalizations, timing each stage separately (compute only, no I/O).
//
// Usage: normalize <matrix file> [output prefix]
// With a prefix, writes <prefix>_zscore.bin and <prefix>_minmax.bin for validation.
#include <chrono>
#include <cstdio>
#include <exception>
#include <string>

#include "matrix.hpp"
#include "normalize.hpp"
#include "stats.hpp"

namespace {

double seconds_since(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 2 && argc != 3) {
        std::fprintf(stderr, "usage: %s <matrix file> [output prefix]\n", argv[0]);
        return 2;
    }
    try {
        const Matrix X = load_matrix(argv[1]);                   // I/O: not timed
        Matrix Z = allocate_matrix<double>(X.rows, X.cols);      // outputs allocated before timing
        Matrix M = allocate_matrix<double>(X.rows, X.cols);

        auto t0 = std::chrono::steady_clock::now();
        const ColumnStats s = stats_two_pass_corrected_seq(X);
        const double t_stats = seconds_since(t0);

        // Each normalization runs twice: the first run also pays the first write to the
        // freshly allocated output (the OS maps its pages only when they are first touched).
        double t_zscore[2], t_minmax[2];
        for (int r = 0; r < 2; ++r) {
            t0 = std::chrono::steady_clock::now();
            zscore_seq(X, s, Z);
            t_zscore[r] = seconds_since(t0);
        }
        for (int r = 0; r < 2; ++r) {
            t0 = std::chrono::steady_clock::now();
            minmax_seq(X, s, M);
            t_minmax[r] = seconds_since(t0);
        }

        std::printf("N=%zu D=%zu            first run   second run\n", X.rows, X.cols);
        std::printf("  stats (corrected)   %.4f s\n", t_stats);
        std::printf("  zscore_seq          %.4f s    %.4f s\n", t_zscore[0], t_zscore[1]);
        std::printf("  minmax_seq          %.4f s    %.4f s\n", t_minmax[0], t_minmax[1]);

        if (argc == 3) {
            const std::string prefix = argv[2];
            save_matrix(prefix + "_zscore.bin", Z.data.get(), Z.rows, Z.cols);
            save_matrix(prefix + "_minmax.bin", M.data.get(), M.rows, M.cols);
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
    return 0;
}
