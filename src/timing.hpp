// Timing helper: run a function a few times to warm up (results discarded), then time it
// several more times and summarise the measurements.
// Only the function call is timed: loading and saving files stay outside.
//
// Two clocks are read around every call:
//   - wall-clock time (std::chrono::steady_clock): the elapsed real time, what the user waits;
//     all speedups are computed from this one;
//   - CPU time (std::clock()): the processor time used by ALL the threads of the process added
//     together, including threads that spin while waiting at a barrier. With perfect
//     parallelism it stays close to the sequential time; the extra is the parallel overhead.
//     Never used as the measured time (with T threads it is ~T times the wall-clock time).
#pragma once

#include <omp.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <ctime>
#include <cstdio>
#include <string>
#include <vector>

struct TimingSummary {
    std::vector<double> runs;   // wall-clock seconds, one per timed run
    double median = 0, mean = 0, stddev = 0, min = 0, max = 0;
    double ci95 = 0;         // half-width of the 95% confidence interval of the mean: mean +- ci95
    double cpu_median = 0;   // median CPU time of all threads (seconds); 0 if not measured
};

// Two-sided 95% quantile of Student's t distribution with df degrees of freedom.
// With few runs the sample standard deviation is uncertain, so the interval is wider than
// mean +- 1.96 std/sqrt(n) of the normal distribution.
inline double student_t95(std::size_t df) {
    static const double table[] = {0,     12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262, 2.228,
                                   2.201, 2.179,  2.160, 2.145, 2.131, 2.120, 2.110, 2.101, 2.093, 2.086,
                                   2.080, 2.074,  2.069, 2.064, 2.060, 2.056, 2.052, 2.048, 2.045, 2.042};
    if (df == 0) return 0.0;
    return df <= 30 ? table[df] : 1.96;
}

inline double median_of(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    const std::size_t n = v.size();
    return n % 2 ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

inline TimingSummary summarise(std::vector<double> runs, const std::vector<double>& cpu_runs = {}) {
    TimingSummary t;
    t.runs = runs;
    if (!cpu_runs.empty()) t.cpu_median = median_of(cpu_runs);
    std::sort(runs.begin(), runs.end());
    const std::size_t n = runs.size();
    t.min = runs.front();
    t.max = runs.back();
    t.median = n % 2 ? runs[n / 2] : 0.5 * (runs[n / 2 - 1] + runs[n / 2]);
    double sum = 0;
    for (double r : runs) sum += r;
    t.mean = sum / double(n);
    double sq = 0;
    for (double r : runs) sq += (r - t.mean) * (r - t.mean);
    t.stddev = n > 1 ? std::sqrt(sq / double(n - 1)) : 0.0;   // sample standard deviation
    t.ci95 = student_t95(n - 1) * t.stddev / std::sqrt(double(n));
    return t;
}

// f is called warmup + runs times; only the last `runs` calls are timed.
template <typename F>
TimingSummary time_runs(F&& f, int warmup = 2, int runs = 5) {
    for (int k = 0; k < warmup; ++k) f();
    std::vector<double> times, cpu;
    times.reserve(runs);
    cpu.reserve(runs);
    for (int k = 0; k < runs; ++k) {
        const std::clock_t c0 = std::clock();
        const auto t0 = std::chrono::steady_clock::now();
        f();
        const auto t1 = std::chrono::steady_clock::now();
        const std::clock_t c1 = std::clock();
        times.push_back(std::chrono::duration<double>(t1 - t0).count());
        cpu.push_back(double(c1 - c0) / CLOCKS_PER_SEC);
    }
    return summarise(times, cpu);
}

inline void print_timing(const char* name, const TimingSummary& t) {
    std::printf("%-18s median %.4f s  mean %.4f +- %.4f s (95%% CI)  std %.4f s  min %.4f s  max %.4f s"
                "  cpu %.4f s  (%zu runs)\n",
                name, t.median, t.mean, t.ci95, t.stddev, t.min, t.max, t.cpu_median, t.runs.size());
}

// OpenMP settings of this run (from OMP_NUM_THREADS and OMP_SCHEDULE), for printing and CSV.
struct RunConfig {
    int threads;
    std::string schedule;   // static, dynamic, guided or auto
    int chunk;              // 0 = default chunk
};

inline RunConfig current_config() {
    omp_sched_t kind;
    int chunk;
    omp_get_schedule(&kind, &chunk);
    const char* name = "auto";
    switch (int(kind) & ~int(omp_sched_monotonic)) {   // ignore the monotonic flag
        case omp_sched_static: name = "static"; break;
        case omp_sched_dynamic: name = "dynamic"; break;
        case omp_sched_guided: name = "guided"; break;
        default: break;
    }
    return {omp_get_max_threads(), name, chunk};
}
