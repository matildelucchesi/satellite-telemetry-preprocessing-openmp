// Whole pipeline, sequential and parallel:
//   1 statistics -> 2 z-score -> 3a covariance -> 3b power iteration -> 3c projection
// Every stage is timed separately (compute only; the input is loaded before any timing).
// Each pipeline runs 1 warm-up time (discarded; it also does the first write to Z) + 5 timed times.
//
// Usage: pca <matrix file> [--seq] [--par] [--inplace] [--csv FILE] [--save PREFIX]
//   --seq / --par  run only that pipeline (default: both, and compare the results)
//   --inplace      z-score in place: Z overwrites X, so only one N x D matrix is in memory
//                  (for the ESA data: 9 GB, input and output together would not fit). X is
//                  read again from the file before every run (not timed), so every run
//                  starts from the same input.
//   --csv FILE     append the per-stage timings to FILE
//   --save PREFIX  write PREFIX_pc1.bin (1 x (D+1): eigenvector, then eigenvalue) and
//                  PREFIX_proj.bin (N x 1: projection) of the parallel pipeline (of the
//                  sequential one with --seq), for scripts/validate_pca.py
//
// Threads: OMP_NUM_THREADS. The parallel pipeline sets the schedule of each stage itself
// (omp_set_schedule), with the best values found in the stage experiments: static for the
// memory-bound stages (1, 2, 3c), dynamic,8 for the covariance (3a); OMP_SCHEDULE is ignored.
// CSV columns (pipeline = seq, par, seq_inplace or par_inplace): pipeline,threads,stage,N,D,median,mean,std,min,max,ci95,cpu_median
//   ci95 = half-width of the 95% confidence interval of the mean; cpu_median = CPU time of all
//   threads (see timing.hpp)
#include <omp.h>

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <ctime>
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

// Wall-clock and CPU time of one stage, started by start() and read by stop().
struct StageTimer {
    Clock::time_point t0;
    std::clock_t c0;
    void start() {
        c0 = std::clock();
        t0 = Clock::now();
    }
    void stop(double& wall, double& cpu) const {
        wall = std::chrono::duration<double>(Clock::now() - t0).count();
        cpu = double(std::clock() - c0) / CLOCKS_PER_SEC;
    }
};

// Z == nullptr: in-place pipeline (z-score overwrites X; X is reloaded from `path` before each run).
PipelineResult run_pipeline(Matrix& X, Matrix* Z, bool parallel, const std::string& path) {
    PipelineResult res;
    res.proj.assign(X.rows, 0.0);
    std::vector<std::vector<double>> times(kStages), cpu_times(kStages);
    std::vector<double> totals, cpu_totals;

    const bool inplace = Z == nullptr;
    const bool print_runs = std::getenv("PCA_PRINT_RUNS") != nullptr;
    for (int run = 0; run < kWarmup + kRuns; ++run) {
        // the in-place run 0 starts from the freshly loaded file; later runs restore X first
        if (inplace && run > 0) reload_matrix(path, X);   // I/O: not timed
        double t[kStages], c[kStages];
        StageTimer timer;
        ColumnStats s;
        Matrix C;

        if (parallel) omp_set_schedule(omp_sched_static, 0);
        timer.start();
        s = parallel ? stats_two_pass_corrected_par(X) : stats_two_pass_corrected_seq(X);
        timer.stop(t[0], c[0]);

        timer.start();
        if (inplace) {
            if (parallel) zscore_inplace_par(X, s); else zscore_inplace_seq(X, s);
        } else {
            if (parallel) zscore_par(X, s, *Z); else zscore_seq(X, s, *Z);
        }
        timer.stop(t[1], c[1]);
        const Matrix& Zr = inplace ? X : *Z;   // the normalized matrix, wherever it is

        if (parallel) omp_set_schedule(omp_sched_dynamic, 8);
        timer.start();
        C = parallel ? covariance_par_reduction(Zr) : covariance_blocked_seq(Zr);
        timer.stop(t[2], c[2]);

        timer.start();
        res.pc = parallel ? power_iteration_par(C, kTol, kMaxIter) : power_iteration_seq(C, kTol, kMaxIter);
        timer.stop(t[3], c[3]);

        if (parallel) omp_set_schedule(omp_sched_static, 0);
        timer.start();
        if (parallel) project_par(Zr, res.pc.v, res.proj); else project_seq(Zr, res.pc.v, res.proj);
        timer.stop(t[4], c[4]);

        if (print_runs) {   // diagnostics: every run, warm-up included (PCA_PRINT_RUNS=1)
            std::fprintf(stderr, "  run %d%s:", run, run < kWarmup ? " (warm-up)" : "");
            for (int k = 0; k < kStages; ++k) std::fprintf(stderr, " %s %.4f", kStageNames[k], t[k]);
            std::fprintf(stderr, "\n");
        }
        if (run >= kWarmup) {
            double sum = 0.0, cpu_sum = 0.0;
            for (int k = 0; k < kStages; ++k) {
                times[k].push_back(t[k]);
                cpu_times[k].push_back(c[k]);
                sum += t[k];
                cpu_sum += c[k];
            }
            totals.push_back(sum);
            cpu_totals.push_back(cpu_sum);
        }
    }
    for (int k = 0; k < kStages; ++k) res.stage.push_back(summarise(times[k], cpu_times[k]));
    res.total = summarise(totals, cpu_totals);
    return res;
}

void print_pipeline(const char* title, const PipelineResult& r, const PipelineResult* seq) {
    std::printf("%s   (median of %d runs; std; CPU time of all threads; %% of total; speedup vs sequential)\n",
                title, kRuns);
    for (int k = 0; k < kStages; ++k) {
        const TimingSummary& t = r.stage[k];
        std::printf("  %-11s %10.6f s  std %.6f  cpu %9.4f s  %5.1f %%", kStageNames[k], t.median, t.stddev,
                    t.cpu_median, 100.0 * t.median / r.total.median);
        if (seq) std::printf("   x%.2f", seq->stage[k].median / t.median);
        std::printf("\n");
    }
    std::printf("  %-11s %10.6f s  std %.6f  cpu %9.4f s", "total", r.total.median, r.total.stddev,
                r.total.cpu_median);
    if (seq) std::printf("           x%.2f", seq->total.median / r.total.median);
    std::printf("\n  lambda1 = %.12f   %d iterations   last change %.1e\n", r.pc.lambda, r.pc.iterations,
                r.pc.change);
}

void write_csv(std::FILE* f, const char* name, const PipelineResult& r, const Matrix& X) {
    const int threads = std::strncmp(name, "seq", 3) == 0 ? 1 : omp_get_max_threads();
    for (int k = 0; k <= kStages; ++k) {
        const TimingSummary& t = k < kStages ? r.stage[k] : r.total;
        std::fprintf(f, "%s,%d,%s,%zu,%zu,%.6g,%.6g,%.6g,%.6g,%.6g,%.6g,%.6g\n", name, threads,
                     k < kStages ? kStageNames[k] : "total", X.rows, X.cols, t.median, t.mean, t.stddev,
                     t.min, t.max, t.ci95, t.cpu_median);
    }
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: %s <matrix file> [--seq] [--par] [--inplace] [--csv FILE] [--save PREFIX]\n", argv[0]);
        return 2;
    }
    bool want_seq = false, want_par = false, inplace = false;
    std::string csv, save;
    for (int a = 2; a < argc; ++a) {
        if (std::strcmp(argv[a], "--seq") == 0) {
            want_seq = true;
        } else if (std::strcmp(argv[a], "--par") == 0) {
            want_par = true;
        } else if (std::strcmp(argv[a], "--inplace") == 0) {
            inplace = true;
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
        Matrix X = load_matrix(argv[1]);   // I/O: not timed
        Matrix Z;                           // separate output, only when not in place
        if (!inplace) Z = allocate_matrix<double>(X.rows, X.cols);
        Matrix* Zp = inplace ? nullptr : &Z;
        std::printf("N=%zu D=%zu threads=%d%s\n", X.rows, X.cols, omp_get_max_threads(),
                    inplace ? "  (z-score in place, X reloaded before each run)" : "");

        std::FILE* f = nullptr;
        if (!csv.empty()) {
            const bool fresh = !std::filesystem::exists(csv) || std::filesystem::file_size(csv) == 0;
            f = std::fopen(csv.c_str(), "a");
            if (!f) throw std::runtime_error("cannot open " + csv);
            if (fresh) std::fprintf(f, "pipeline,threads,stage,N,D,median,mean,std,min,max,ci95,cpu_median\n");
        }

        PipelineResult seq, par;
        if (want_seq) {
            seq = run_pipeline(X, Zp, false, argv[1]);
            print_pipeline("sequential", seq, nullptr);
            if (f) write_csv(f, inplace ? "seq_inplace" : "seq", seq, X);
        }
        if (want_par) {
            if (inplace && want_seq) reload_matrix(argv[1], X);   // the sequential runs overwrote X
            par = run_pipeline(X, Zp, true, argv[1]);
            print_pipeline("parallel", par, want_seq ? &seq : nullptr);
            if (f) write_csv(f, inplace ? "par_inplace" : "par", par, X);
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
