// Stage 3a driver: covariance of the z-scored data, sequential and parallel versions.
//
// Usage: covariance <matrix file> [--csv FILE] [--save PREFIX] [variant ...]
//   variants: naive_seq blocked_seq par_critical par_reduction par_atomic par_cols
//             (default: all except naive_seq and par_atomic, the two slow ones)
//   --csv FILE     append the timings to FILE
//   --save PREFIX  write every computed covariance to PREFIX_<variant>.bin
// Threads and schedule come from the environment: OMP_NUM_THREADS, OMP_SCHEDULE.
//
// Stages 1-2 (statistics, z-score) are computed first and not timed; then the original matrix
// is freed, so only Z is in memory. Each variant: 1 warm-up run discarded + 5 timed runs.
// Every result is compared with blocked_seq (computed once, not timed).
// CSV columns: variant,threads,schedule,chunk,N,D,median,mean,std,min,max,GFLOPs,max_abs_diff,ci95,cpu_median
#include <cmath>
#include <cstdio>
#include <cstring>
#include <exception>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <vector>

#include "covariance.hpp"
#include "matrix.hpp"
#include "normalize.hpp"
#include "stats.hpp"
#include "timing.hpp"

namespace {

struct Variant {
    const char* name;
    Matrix (*fn)(const Matrix&);
    bool by_default;
};

const Variant kVariants[] = {
    {"naive_seq", covariance_naive_seq, false},
    {"blocked_seq", covariance_blocked_seq, true},
    {"par_critical", covariance_par_critical, true},
    {"par_reduction", covariance_par_reduction, true},
    {"par_atomic", covariance_par_atomic, false},
    {"par_cols", covariance_par_cols, true},
};

double max_abs_diff(const Matrix& A, const Matrix& B) {
    double m = 0.0;
    for (std::size_t k = 0; k < A.rows * A.cols; ++k) {
        m = std::fmax(m, std::fabs(A.data[k] - B.data[k]));
    }
    return m;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: %s <matrix file> [--csv FILE] [--save PREFIX] [variant ...]\n", argv[0]);
        return 2;
    }
    std::string csv, save;
    std::vector<std::string> wanted;
    for (int a = 2; a < argc; ++a) {
        if (std::strcmp(argv[a], "--csv") == 0 && a + 1 < argc) {
            csv = argv[++a];
        } else if (std::strcmp(argv[a], "--save") == 0 && a + 1 < argc) {
            save = argv[++a];
        } else {
            wanted.emplace_back(argv[a]);
        }
    }
    for (const std::string& w : wanted) {
        bool known = false;
        for (const Variant& v : kVariants) known = known || w == v.name;
        if (!known) {
            std::fprintf(stderr, "unknown variant: %s\n", w.c_str());
            return 2;
        }
    }
    try {
        Matrix Z;
        {
            const Matrix X = load_matrix(argv[1]);   // freed at the end of this block
            Z = allocate_matrix<double>(X.rows, X.cols);
            zscore_par(X, stats_two_pass_corrected_par(X), Z);   // stages 1-2, not timed
        }
        const RunConfig cfg = current_config();
        const double N = double(Z.rows);
        const double D = double(Z.cols);
        const double flops = N * D * (D + 1.0);   // upper triangle: D(D+1)/2 multiply-adds per row
        std::printf("N=%zu D=%zu threads=%d schedule=%s,%d  (%.1f GFLOP per covariance)\n", Z.rows,
                    Z.cols, cfg.threads, cfg.schedule.c_str(), cfg.chunk, flops * 1e-9);

        const Matrix ref = covariance_blocked_seq(Z);   // reference for the comparisons

        std::FILE* f = nullptr;
        if (!csv.empty()) {
            const bool fresh = !std::filesystem::exists(csv) || std::filesystem::file_size(csv) == 0;
            f = std::fopen(csv.c_str(), "a");
            if (!f) throw std::runtime_error("cannot open " + csv);
            if (fresh) {
                std::fprintf(f, "variant,threads,schedule,chunk,N,D,median,mean,std,min,max,GFLOPs,max_abs_diff,ci95,cpu_median\n");
            }
        }

        for (const Variant& v : kVariants) {
            bool run = wanted.empty() ? v.by_default : false;
            for (const std::string& w : wanted) run = run || w == v.name;
            if (!run) continue;

            Matrix C;
            const TimingSummary t = time_runs([&] { C = v.fn(Z); }, 1, 5);
            const double diff = max_abs_diff(ref, C);
            print_timing(v.name, t);
            std::printf("%-18s %.2f GFLOP/s   max |C - blocked_seq| %.1e\n", "", flops / t.median * 1e-9, diff);
            if (f) {
                std::fprintf(f, "%s,%d,%s,%d,%zu,%zu,%.6g,%.6g,%.6g,%.6g,%.6g,%.4g,%.3g,%.6g,%.6g\n", v.name, cfg.threads,
                             cfg.schedule.c_str(), cfg.chunk, Z.rows, Z.cols, t.median, t.mean, t.stddev,
                             t.min, t.max, flops / t.median * 1e-9, diff, t.ci95, t.cpu_median);
            }
            if (!save.empty()) {
                save_matrix(save + "_" + v.name + ".bin", C.data.get(), C.rows, C.cols);
            }
        }
        if (f) std::fclose(f);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
    return 0;
}
