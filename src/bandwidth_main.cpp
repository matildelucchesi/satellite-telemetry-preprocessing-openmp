// Memory bandwidth benchmark in the style of STREAM (J. D. McCalpin, "Memory Bandwidth and
// Machine Balance in Current High Performance Computers", 1995; www.cs.virginia.edu/stream).
// Measures the bandwidth that OpenMP loops can actually get from RAM on this machine: the
// "memory roof" of the roofline model, to compare with the GB/s of the pipeline stages.
//
// Kernels (a, b, c: arrays of n doubles, much larger than the caches; s: a scalar):
//   read    sum += a[i]            8 bytes per element   (like the statistics: read only)
//   copy    c[i] = a[i]           16 bytes per element
//   scale   c[i] = s * a[i]       16 bytes per element   (like the z-score: read X, write Z)
//   add     c[i] = a[i] + b[i]    24 bytes per element
//   triad   c[i] = a[i] + s*b[i]  24 bytes per element
// Byte counts follow the STREAM convention: each array read or written counts once. The
// hardware may move more (write-allocate: a written cache line is first read), so the real
// traffic of copy/scale/add/triad can be higher than reported.
// Only c is written and a, b never change, so every kernel can be repeated and checked.
//
// Usage: bandwidth [n (default 50000000)] [csv file]
// Threads: OMP_NUM_THREADS. Schedule is always static, same as the initialization, so each
// thread works on the pages it touched first (first touch).
// Each kernel: 2 warm-up runs discarded + 10 timed runs; STREAM reports the best (minimum)
// time, we report best and median.
// The loops are vectorized on purpose in every build: this measures the hardware, not our code.
#include <omp.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <functional>
#include <stdexcept>
#include <string>

#include "matrix.hpp"
#include "timing.hpp"

int main(int argc, char** argv) {
    try {
        const std::size_t n = argc >= 2 ? std::strtoull(argv[1], nullptr, 10) : 50'000'000;
        const std::string csv = argc >= 3 ? argv[2] : "";
        const int threads = omp_get_max_threads();

        Matrix A = allocate_matrix<double>(n, 1);
        Matrix B = allocate_matrix<double>(n, 1);
        Matrix C = allocate_matrix<double>(n, 1);
        double* __restrict a = A.data.get();
        double* __restrict b = B.data.get();
        double* __restrict c = C.data.get();
        const double s = 3.0;

        // parallel first touch: each page is placed when first written, by the thread that
        // will use it in the kernels (same static split)
        #pragma omp parallel for schedule(static)
        for (std::size_t i = 0; i < n; ++i) {
            a[i] = 1.0;
            b[i] = 2.0;
            c[i] = 0.0;
        }

        std::printf("n=%zu doubles per array (%.0f MB each), threads=%d\n", n, n * 8.0 / 1e6, threads);

        double sum = 0.0;
        struct Kernel {
            const char* name;
            double bytes_per_element;
            double expected;   // expected value of c[i] (or of sum / n for read)
            std::function<void()> run;
        };
        const Kernel kernels[] = {
            {"read", 8, 1.0, [&] {
                 double t = 0.0;
                 #pragma omp parallel for simd schedule(static) reduction(+ : t)
                 for (std::size_t i = 0; i < n; ++i) t += a[i];
                 sum = t;
             }},
            {"copy", 16, 1.0, [&] {
                 #pragma omp parallel for simd schedule(static)
                 for (std::size_t i = 0; i < n; ++i) c[i] = a[i];
             }},
            {"scale", 16, 3.0, [&] {
                 #pragma omp parallel for simd schedule(static)
                 for (std::size_t i = 0; i < n; ++i) c[i] = s * a[i];
             }},
            {"add", 24, 3.0, [&] {
                 #pragma omp parallel for simd schedule(static)
                 for (std::size_t i = 0; i < n; ++i) c[i] = a[i] + b[i];
             }},
            {"triad", 24, 7.0, [&] {
                 #pragma omp parallel for simd schedule(static)
                 for (std::size_t i = 0; i < n; ++i) c[i] = a[i] + s * b[i];
             }},
        };

        std::FILE* f = nullptr;
        if (!csv.empty()) {
            const bool fresh = !std::filesystem::exists(csv) || std::filesystem::file_size(csv) == 0;
            f = std::fopen(csv.c_str(), "a");
            if (!f) throw std::runtime_error("cannot open " + csv);
            if (fresh) std::fprintf(f, "kernel,threads,n,median,mean,std,min,max,GBps_best,GBps_median\n");
        }

        for (const Kernel& k : kernels) {
            const TimingSummary t = time_runs(k.run, 2, 10);
            // check the result: catches a wrong loop (and stops the compiler removing the work)
            const bool ok = std::string(k.name) == "read"
                                ? std::fabs(sum - double(n) * k.expected) <= 1e-6 * double(n)
                                : c[0] == k.expected && c[n / 2] == k.expected && c[n - 1] == k.expected;
            if (!ok) throw std::runtime_error(std::string("wrong result in kernel ") + k.name);
            const double bytes = k.bytes_per_element * double(n);
            const double best = bytes / t.min / 1e9;
            const double med = bytes / t.median / 1e9;
            std::printf("%-6s best %6.1f GB/s  median %6.1f GB/s  (median %.4f s, std %.4f s)\n", k.name, best,
                        med, t.median, t.stddev);
            if (f) {
                std::fprintf(f, "%s,%d,%zu,%.6g,%.6g,%.6g,%.6g,%.6g,%.4g,%.4g\n", k.name, threads, n, t.median,
                             t.mean, t.stddev, t.min, t.max, best, med);
            }
        }
        if (f) std::fclose(f);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
    return 0;
}
