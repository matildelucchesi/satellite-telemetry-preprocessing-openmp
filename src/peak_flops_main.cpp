// Compute peak benchmark: the most floating-point operations per second this CPU actually does
// with OpenMP threads, with and without SIMD. It is the "compute roof" of the roofline model,
// next to the memory roof measured by bandwidth_main.cpp.
//
// Each thread runs K independent chains of FMA (fused multiply-add: a*b + c = 2 FLOP) on values
// kept in registers: no memory traffic, only arithmetic.
//   - K independent chains: an FMA takes ~4 cycles before its result can be used and a P-core
//     can start 2 FMAs per cycle, so at least 4 x 2 = 8 chains are needed to keep both FMA
//     units busy; with one chain the loop would measure latency, not throughput.
//   - avx2: each FMA works on 4 doubles (256-bit vector) -> 8 FLOP per instruction
//   - scalar: each FMA works on 1 double                  -> 2 FLOP per instruction
// Intrinsics are used (not plain loops) so that the compiler cannot change the instruction mix:
// the scalar version stays scalar in every build. Needs AVX2 + FMA (-march=native).
//
// Usage: peak_flops [iterations per thread (default 100000000)] [csv file]
// Threads: OMP_NUM_THREADS. 2 warm-up runs + 5 timed runs (timing.hpp).
#include <immintrin.h>
#include <omp.h>

#include <cstdio>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <stdexcept>
#include <string>

#include "timing.hpp"

namespace {

constexpr int K = 12;   // independent FMA chains per thread

// acc = acc * m + a keeps every value near 1 (no overflow, no denormals, which are slow)
double run_avx2(long iters) {
    const __m256d m = _mm256_set1_pd(0.999999);
    const __m256d a = _mm256_set1_pd(1e-6);
    __m256d acc[K];
    for (int k = 0; k < K; ++k) acc[k] = _mm256_set1_pd(1.0 + k * 1e-3);
    for (long i = 0; i < iters; ++i) {
        for (int k = 0; k < K; ++k) acc[k] = _mm256_fmadd_pd(acc[k], m, a);
    }
    __m256d s = acc[0];
    for (int k = 1; k < K; ++k) s = _mm256_add_pd(s, acc[k]);
    alignas(32) double out[4];
    _mm256_store_pd(out, s);
    return out[0] + out[1] + out[2] + out[3];
}

double run_scalar(long iters) {
    const __m128d m = _mm_set_sd(0.999999);
    const __m128d a = _mm_set_sd(1e-6);
    __m128d acc[K];
    for (int k = 0; k < K; ++k) acc[k] = _mm_set_sd(1.0 + k * 1e-3);
    for (long i = 0; i < iters; ++i) {
        for (int k = 0; k < K; ++k) acc[k] = _mm_fmadd_sd(acc[k], m, a);   // 1 double
    }
    double s = 0.0;
    for (int k = 0; k < K; ++k) s += _mm_cvtsd_f64(acc[k]);
    return s;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        const long iters = argc >= 2 ? std::strtol(argv[1], nullptr, 10) : 100'000'000;
        const std::string csv = argc >= 3 ? argv[2] : "";
        const int threads = omp_get_max_threads();
        std::printf("threads=%d, %ld iterations x %d FMA chains per thread\n", threads, iters, K);

        std::FILE* f = nullptr;
        if (!csv.empty()) {
            const bool fresh = !std::filesystem::exists(csv) || std::filesystem::file_size(csv) == 0;
            f = std::fopen(csv.c_str(), "a");
            if (!f) throw std::runtime_error("cannot open " + csv);
            if (fresh) std::fprintf(f, "kernel,threads,median,mean,std,min,max,GFLOPs_best,GFLOPs_median\n");
        }

        struct Kernel {
            const char* name;
            double flop_per_fma;
            double (*fn)(long);
        };
        const Kernel kernels[] = {{"avx2", 8.0, run_avx2}, {"scalar", 2.0, run_scalar}};

        for (const Kernel& k : kernels) {
            double check = 0.0;
            const TimingSummary t = time_runs([&] {
                double total = 0.0;
                #pragma omp parallel reduction(+ : total)
                total += k.fn(iters);
                check = total;   // used below, so the work cannot be removed
            });
            const double flop = double(threads) * double(iters) * K * k.flop_per_fma;
            const double best = flop / t.min / 1e9;
            const double med = flop / t.median / 1e9;
            std::printf("%-7s best %7.1f GFLOP/s  median %7.1f GFLOP/s  (%.1f per thread; median %.4f s, std %.4f s)"
                        "  check %.3f\n",
                        k.name, best, med, med / threads, t.median, t.stddev, check / threads);
            if (f) {
                std::fprintf(f, "%s,%d,%.6g,%.6g,%.6g,%.6g,%.6g,%.4g,%.4g\n", k.name, threads, t.median, t.mean,
                             t.stddev, t.min, t.max, best, med);
            }
        }
        if (f) std::fclose(f);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
    return 0;
}
