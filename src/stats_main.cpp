// Stage 1 driver: load a matrix, compute per-column statistics with the sequential and the
// parallel version, report times (2 warm-up runs discarded, 5 timed runs), the speedup and the
// largest difference between the two results; optionally save the parallel results.
//
// Usage: stats <matrix file> [results file]
// Threads and schedule come from the environment: OMP_NUM_THREADS, OMP_SCHEDULE.
// The results file is a 4 x D matrix: rows are mean, std, min, max.
#include <omp.h>

#include <cmath>
#include <cstdio>
#include <exception>
#include <vector>

#include "matrix.hpp"
#include "stats.hpp"
#include "timing.hpp"

namespace {

// Largest relative difference over all columns and all four statistics.
double max_rel_diff(const ColumnStats& a, const ColumnStats& b) {
    double worst = 0.0;
    const std::vector<double>* va[] = {&a.mean, &a.std, &a.min, &a.max};
    const std::vector<double>* vb[] = {&b.mean, &b.std, &b.min, &b.max};
    for (int k = 0; k < 4; ++k) {
        for (std::size_t j = 0; j < va[k]->size(); ++j) {
            const double x = (*va[k])[j];
            const double y = (*vb[k])[j];
            const double scale = std::fmax(std::fabs(x), 1e-300);
            worst = std::fmax(worst, std::fabs(x - y) / scale);
        }
    }
    return worst;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 2 && argc != 3) {
        std::fprintf(stderr, "usage: %s <matrix file> [results file]\n", argv[0]);
        return 2;
    }
    try {
        const Matrix X = load_matrix(argv[1]);   // I/O: outside the timed region

        omp_sched_t kind;
        int chunk;
        omp_get_schedule(&kind, &chunk);
        std::printf("N=%zu D=%zu threads=%d schedule=%d chunk=%d\n", X.rows, X.cols,
                    omp_get_max_threads(), int(kind), chunk);

        ColumnStats seq, par;
        const TimingSummary ts = time_runs([&] { seq = stats_two_pass_corrected_seq(X); });
        const TimingSummary tp = time_runs([&] { par = stats_two_pass_corrected_par(X); });
        print_timing("sequential", ts);
        print_timing("parallel", tp);
        std::printf("speedup (median) %.2f   max relative difference seq/par %.2e\n",
                    ts.median / tp.median, max_rel_diff(seq, par));

        if (argc == 3) {
            const std::size_t D = X.cols;
            std::vector<double> out(4 * D);
            for (std::size_t j = 0; j < D; ++j) {
                out[0 * D + j] = par.mean[j];
                out[1 * D + j] = par.std[j];
                out[2 * D + j] = par.min[j];
                out[3 * D + j] = par.max[j];
            }
            save_matrix(argv[2], out.data(), 4, D);
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
    return 0;
}
