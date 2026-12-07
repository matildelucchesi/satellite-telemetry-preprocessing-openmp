// Stage 2 driver: z-score and min-max normalization, sequential and parallel.
//
// Usage: normalize <matrix file> [--csv FILE] [--save PREFIX]
//   --csv FILE     append the timings to FILE
//   --save PREFIX  write the parallel results to PREFIX_zscore.bin and PREFIX_minmax.bin
// Threads and schedule come from the environment: OMP_NUM_THREADS, OMP_SCHEDULE.
//
// Two timings for every function (compute only, no I/O; statistics computed once, not timed):
//   first   3 runs, each on a freshly allocated output: includes the cost of the first write
//           to every memory page (page faults, "first touch")
//   steady  2 warm-up runs discarded + 5 timed runs on an output already written once
// The parallel results are compared bit for bit with the sequential ones (through a checksum
// of the whole output, so that only one output matrix is in memory at a time).
// CSV columns: function,phase,threads,schedule,chunk,N,D,median,mean,std,min,max,GBps
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <vector>

#include "matrix.hpp"
#include "normalize.hpp"
#include "stats.hpp"
#include "timing.hpp"

namespace {

using NormFn = void (*)(const Matrix&, const ColumnStats&, Matrix&);

// Checksum of all the bits of a matrix: equal outputs give equal checksums, and any single
// different bit changes it (with overwhelming probability).
std::uint64_t checksum(const Matrix& M) {
    const std::size_t n = M.rows * M.cols;
    std::uint64_t h = 1469598103934665603ULL;
    for (std::size_t k = 0; k < n; ++k) {
        std::uint64_t bits;
        std::memcpy(&bits, &M.data[k], sizeof bits);
        h = (h ^ bits) * 1099511628211ULL;
    }
    return h;
}

}  // namespace

int main(int argc, char** argv) {
    std::string csv, save;
    if (argc < 2) {
        std::fprintf(stderr, "usage: %s <matrix file> [--csv FILE] [--save PREFIX]\n", argv[0]);
        return 2;
    }
    for (int a = 2; a < argc; ++a) {
        if (std::strcmp(argv[a], "--csv") == 0 && a + 1 < argc) {
            csv = argv[++a];
        } else if (std::strcmp(argv[a], "--save") == 0 && a + 1 < argc) {
            save = argv[++a];
        } else {
            std::fprintf(stderr, "unknown argument: %s\n", argv[a]);
            return 2;
        }
    }
    try {
        const Matrix X = load_matrix(argv[1]);   // I/O: not timed
        const ColumnStats s = stats_two_pass_corrected_seq(X);
        const RunConfig cfg = current_config();
        // bytes moved by one normalization: read X once, write the output once
        const double bytes = 2.0 * double(X.rows) * double(X.cols) * sizeof(double);
        std::printf("N=%zu D=%zu threads=%d schedule=%s,%d\n", X.rows, X.cols, cfg.threads,
                    cfg.schedule.c_str(), cfg.chunk);

        std::FILE* f = nullptr;
        if (!csv.empty()) {
            const bool fresh = !std::filesystem::exists(csv) || std::filesystem::file_size(csv) == 0;
            f = std::fopen(csv.c_str(), "a");
            if (!f) throw std::runtime_error("cannot open " + csv);
            if (fresh) std::fprintf(f, "function,phase,threads,schedule,chunk,N,D,median,mean,std,min,max,GBps\n");
        }

        struct Fn {
            const char* name;
            NormFn fn;
            const char* sequential_twin;   // name of the function it must match bit for bit
        };
        const Fn fns[] = {{"zscore_seq", zscore_seq, nullptr},
                          {"zscore_par", zscore_par, "zscore_seq"},
                          {"minmax_seq", minmax_seq, nullptr},
                          {"minmax_par", minmax_par, "minmax_seq"}};
        std::vector<std::pair<std::string, std::uint64_t>> sums;

        for (const Fn& fn : fns) {
            // first touch: fresh output every time (the previous one is freed at the end of
            // each iteration, so only one output exists at a time)
            std::vector<double> first;
            for (int k = 0; k < 3; ++k) {
                Matrix out = allocate_matrix<double>(X.rows, X.cols);
                const auto t0 = std::chrono::steady_clock::now();
                fn.fn(X, s, out);
                const auto t1 = std::chrono::steady_clock::now();
                first.push_back(std::chrono::duration<double>(t1 - t0).count());
            }
            const TimingSummary tf = summarise(first);

            Matrix out = allocate_matrix<double>(X.rows, X.cols);
            const TimingSummary ts = time_runs([&] { fn.fn(X, s, out); });

            const std::uint64_t h = checksum(out);   // not timed
            sums.emplace_back(fn.name, h);
            const char* same = "";
            if (fn.sequential_twin) {
                bool ok = false;
                for (const auto& [name, value] : sums) ok = ok || (name == fn.sequential_twin && value == h);
                same = ok ? "  identical to sequential" : "  DIFFERENT FROM SEQUENTIAL";
            }

            std::printf("%s%s\n", fn.name, same);
            const std::string label_f = "  first touch";
            const std::string label_s = "  steady";
            print_timing(label_f.c_str(), tf);
            print_timing(label_s.c_str(), ts);
            std::printf("  steady bandwidth (read + write) %.1f GB/s\n", bytes / ts.median / 1e9);

            if (f) {
                for (const auto& [phase, t] : {std::pair{"first", tf}, std::pair{"steady", ts}}) {
                    std::fprintf(f, "%s,%s,%d,%s,%d,%zu,%zu,%.6g,%.6g,%.6g,%.6g,%.6g,%.4g\n", fn.name, phase,
                                 cfg.threads, cfg.schedule.c_str(), cfg.chunk, X.rows, X.cols, t.median,
                                 t.mean, t.stddev, t.min, t.max, bytes / t.median / 1e9);
                }
            }
            if (!save.empty() && fn.sequential_twin) {   // save the parallel results
                const std::string kind = std::strncmp(fn.name, "zscore", 6) == 0 ? "_zscore.bin" : "_minmax.bin";
                save_matrix(save + kind, out.data.get(), out.rows, out.cols);
            }
        }
        if (f) std::fclose(f);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
    return 0;
}
