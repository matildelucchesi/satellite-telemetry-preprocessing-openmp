// Whole pipeline, sequential and parallel:
//   1 statistics -> 2 z-score -> 3a covariance -> 3b power iteration -> 3c projection
// Every stage is timed separately (compute only; the input is loaded before any timing).
// Each pipeline runs 1 warm-up time (discarded; it also does the first write to Z) + 5 timed times.
//
// Usage: pca <matrix file> [--seq] [--par] [--csv FILE] [--save PREFIX]
//   --seq / --par  run only that pipeline (default: both, and compare the results)
//   --csv FILE     append the per-stage timings to FILE
//   --save PREFIX  write PREFIX_pc1.bin (1 x (D+1): eigenvector, then eigenvalue) and
//                  PREFIX_proj.bin (N x 1: projection) of the parallel pipeline (of the
//                  sequential one with --seq), for scripts/validate_pca.py
//
// Threads: OMP_NUM_THREADS. The parallel pipeline sets the schedule of each stage itself
// (omp_set_schedule), with the best values found in the stage experiments: static for the
// memory-bound stages (1, 2, 3c), dynamic,8 for the covariance (3a); OMP_SCHEDULE is ignored.
// CSV columns: pipeline,threads,stage,N,D,median,mean,std,min,max
#include <omp.h>

#include <chrono>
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
#include "pca.hpp"
#include "stats.hpp"
#include "timing.hpp"

namespace {

using Clock = std::chrono::steady_clock;

constexpr double kTol = 1e-12;
constexpr int kMaxIter = 1000;
constexpr int kWarmup = 1;
constexpr int kRuns = 5;

constexpr int kStages = 5;
const char* const kStageNames[kStages] = {"statistics", "zscore", "covariance", "power", "projection"};

struct PipelineResult {
    PowerResult pc;
    std::vector<double> proj;
    std::vector<TimingSummary> stage;   // one per stage
    TimingSummary total;
};

double seconds_since(Clock::time_point t0) {
    return std::chrono::duration<double>(Clock::now() - t0).count();
}

PipelineResult run_pipeline(const Matrix& X, Matrix& Z, bool parallel) {
    PipelineResult res;
    res.proj.assign(X.rows, 0.0);
    std::vector<std::vector<double>> times(kStages);
    std::vector<double> totals;

    for (int run = 0; run < kWarmup + kRuns; ++run) {
        double t[kStages];
        Clock::time_point t0;
        ColumnStats s;
        Matrix C;

        if (parallel) omp_set_schedule(omp_sched_static, 0);
        t0 = Clock::now();
        s = parallel ? stats_two_pass_corrected_par(X) : stats_two_pass_corrected_seq(X);
        t[0] = seconds_since(t0);

        t0 = Clock::now();
        if (parallel) zscore_par(X, s, Z); else zscore_seq(X, s, Z);
        t[1] = seconds_since(t0);

        if (parallel) omp_set_schedule(omp_sched_dynamic, 8);
        t0 = Clock::now();
        C = parallel ? covariance_par_reduction(Z) : covariance_blocked_seq(Z);
        t[2] = seconds_since(t0);

        t0 = Clock::now();
        res.pc = parallel ? power_iteration_par(C, kTol, kMaxIter) : power_iteration_seq(C, kTol, kMaxIter);
        t[3] = seconds_since(t0);

        if (parallel) omp_set_schedule(omp_sched_static, 0);
        t0 = Clock::now();
        if (parallel) project_par(Z, res.pc.v, res.proj); else project_seq(Z, res.pc.v, res.proj);
        t[4] = seconds_since(t0);

        if (run >= kWarmup) {
            double sum = 0.0;
            for (int k = 0; k < kStages; ++k) {
                times[k].push_back(t[k]);
                sum += t[k];
            }
            totals.push_back(sum);
        }
    }
    for (int k = 0; k < kStages; ++k) res.stage.push_back(summarise(times[k]));
    res.total = summarise(totals);
    return res;
}

void print_pipeline(const char* title, const PipelineResult& r, const PipelineResult* seq) {
    std::printf("%s   (median of %d runs; %% of total; speedup vs sequential)\n", title, kRuns);
    for (int k = 0; k < kStages; ++k) {
        const TimingSummary& t = r.stage[k];
        std::printf("  %-11s %10.6f s  std %.6f  %5.1f %%", kStageNames[k], t.median, t.stddev,
                    100.0 * t.median / r.total.median);
        if (seq) std::printf("   x%.2f", seq->stage[k].median / t.median);
        std::printf("\n");
    }
    std::printf("  %-11s %10.6f s  std %.6f", "total", r.total.median, r.total.stddev);
    if (seq) std::printf("           x%.2f", seq->total.median / r.total.median);
    std::printf("\n  lambda1 = %.12f   %d iterations   last change %.1e\n", r.pc.lambda, r.pc.iterations,
                r.pc.change);
}

void write_csv(std::FILE* f, const char* name, const PipelineResult& r, const Matrix& X) {
    const int threads = std::strcmp(name, "seq") == 0 ? 1 : omp_get_max_threads();
    for (int k = 0; k <= kStages; ++k) {
        const TimingSummary& t = k < kStages ? r.stage[k] : r.total;
        std::fprintf(f, "%s,%d,%s,%zu,%zu,%.6g,%.6g,%.6g,%.6g,%.6g\n", name, threads,
                     k < kStages ? kStageNames[k] : "total", X.rows, X.cols, t.median, t.mean, t.stddev,
                     t.min, t.max);
    }
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: %s <matrix file> [--seq] [--par] [--csv FILE] [--save PREFIX]\n", argv[0]);
        return 2;
    }
    bool want_seq = false, want_par = false;
    std::string csv, save;
    for (int a = 2; a < argc; ++a) {
        if (std::strcmp(argv[a], "--seq") == 0) {
            want_seq = true;
        } else if (std::strcmp(argv[a], "--par") == 0) {
            want_par = true;
        } else if (std::strcmp(argv[a], "--csv") == 0 && a + 1 < argc) {
            csv = argv[++a];
        } else if (std::strcmp(argv[a], "--save") == 0 && a + 1 < argc) {
            save = argv[++a];
        } else {
            std::fprintf(stderr, "unknown argument: %s\n", argv[a]);
            return 2;
        }
    }
    if (!want_seq && !want_par) want_seq = want_par = true;

    try {
        const Matrix X = load_matrix(argv[1]);   // I/O: not timed
        Matrix Z = allocate_matrix<double>(X.rows, X.cols);
        std::printf("N=%zu D=%zu threads=%d\n", X.rows, X.cols, omp_get_max_threads());

        std::FILE* f = nullptr;
        if (!csv.empty()) {
            const bool fresh = !std::filesystem::exists(csv) || std::filesystem::file_size(csv) == 0;
            f = std::fopen(csv.c_str(), "a");
            if (!f) throw std::runtime_error("cannot open " + csv);
            if (fresh) std::fprintf(f, "pipeline,threads,stage,N,D,median,mean,std,min,max\n");
        }

        PipelineResult seq, par;
        if (want_seq) {
            seq = run_pipeline(X, Z, false);
            print_pipeline("sequential", seq, nullptr);
            if (f) write_csv(f, "seq", seq, X);
        }
        if (want_par) {
            par = run_pipeline(X, Z, true);
            print_pipeline("parallel", par, want_seq ? &seq : nullptr);
            if (f) write_csv(f, "par", par, X);
        }
        if (want_seq && want_par) {
            double dv = 0.0, dp = 0.0;
            for (std::size_t j = 0; j < X.cols; ++j) dv = std::fmax(dv, std::fabs(seq.pc.v[j] - par.pc.v[j]));
            for (std::size_t i = 0; i < X.rows; ++i) dp = std::fmax(dp, std::fabs(seq.proj[i] - par.proj[i]));
            std::printf("seq vs par: max |v| diff %.1e   |lambda| diff %.1e   max |projection| diff %.1e\n", dv,
                        std::fabs(seq.pc.lambda - par.pc.lambda), dp);
        }
        if (f) std::fclose(f);

        if (!save.empty()) {
            const PipelineResult& r = want_par ? par : seq;
            std::vector<double> pc1(r.pc.v);
            pc1.push_back(r.pc.lambda);
            save_matrix(save + "_pc1.bin", pc1.data(), 1, pc1.size());
            save_matrix(save + "_proj.bin", r.proj.data(), r.proj.size(), 1);
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
    return 0;
}
