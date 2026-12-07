// Timing helper: run a function a few times to warm up (results discarded), then time it
// several more times and summarise the measurements.
// Only the function call is timed: loading and saving files stay outside.
#pragma once

#include <omp.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

struct TimingSummary {
    std::vector<double> runs;   // seconds, one per timed run
    double median = 0, mean = 0, stddev = 0, min = 0, max = 0;
};

inline TimingSummary summarise(std::vector<double> runs) {
    TimingSummary t;
    t.runs = runs;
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
    return t;
}

// f is called warmup + runs times; only the last `runs` calls are timed.
template <typename F>
TimingSummary time_runs(F&& f, int warmup = 2, int runs = 5) {
    for (int k = 0; k < warmup; ++k) f();
    std::vector<double> times;
    times.reserve(runs);
    for (int k = 0; k < runs; ++k) {
        const auto t0 = std::chrono::steady_clock::now();
        f();
        const auto t1 = std::chrono::steady_clock::now();
        times.push_back(std::chrono::duration<double>(t1 - t0).count());
    }
    return summarise(times);
}

inline void print_timing(const char* name, const TimingSummary& t) {
    std::printf("%-18s median %.4f s  mean %.4f s  std %.4f s  min %.4f s  max %.4f s  (%zu runs)\n",
                name, t.median, t.mean, t.stddev, t.min, t.max, t.runs.size());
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
