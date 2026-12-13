// Layout experiment driver: per-column statistics (corrected two-pass) with three
// layout / scan-order combinations, sequential and parallel (see layout.hpp).
//
// Usage: layout <matrix file> [csv file] [variant ...]
//   variants: rows_seq rows_par bycols_seq bycols_par colmajor_seq colmajor_par transpose
//   (default: all). "transpose" times the conversion to column-major itself.
// Threads and schedule come from the environment: OMP_NUM_THREADS, OMP_SCHEDULE.
// Every variant: 2 warm-up runs discarded + 5 timed runs; results compared with rows_seq.
// CSV columns: variant,threads,schedule,chunk,N,D,median,mean,std,min,max,GBps,max_rel_diff
#include <cmath>
#include <cstdio>
#include <cstring>
#include <exception>
#include <filesystem>
#include <functional>
#include <stdexcept>
#include <string>
#include <vector>

#include "layout.hpp"
#include "matrix.hpp"
#include "stats.hpp"
#include "timing.hpp"

namespace {

double max_rel_diff(const ColumnStats& a, const ColumnStats& b) {
    double worst = 0.0;
    const std::vector<double>* va[] = {&a.mean, &a.std, &a.min, &a.max};
    const std::vector<double>* vb[] = {&b.mean, &b.std, &b.min, &b.max};
    for (int k = 0; k < 4; ++k) {
        for (std::size_t j = 0; j < va[k]->size(); ++j) {
            const double x = (*va[k])[j];
            const double y = (*vb[k])[j];
            worst = std::fmax(worst, std::fabs(x - y) / std::fmax(std::fabs(x), 1e-300));
        }
    }
    return worst;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: %s <matrix file> [csv file] [variant ...]\n", argv[0]);
        return 2;
    }
    try {
        const Matrix X = load_matrix(argv[1]);   // I/O: not timed
        const Matrix XT = to_column_major(X);    // column-major copy, made once (timed separately)
        const std::string csv = argc >= 3 ? argv[2] : "";
        const RunConfig cfg = current_config();
        const double bytes = 2.0 * double(X.rows) * double(X.cols) * sizeof(double);   // two passes
        std::printf("N=%zu D=%zu threads=%d schedule=%s,%d\n", X.rows, X.cols, cfg.threads,
                    cfg.schedule.c_str(), cfg.chunk);

        const ColumnStats ref = stats_two_pass_corrected_seq(X);

        struct Variant {
            const char* name;
            std::function<ColumnStats()> fn;
        };
        const Variant variants[] = {
            {"rows_seq", [&] { return stats_two_pass_corrected_seq(X); }},
            {"rows_par", [&] { return stats_two_pass_corrected_par(X); }},
            {"bycols_seq", [&] { return stats_bycols_seq(X); }},
            {"bycols_par", [&] { return stats_bycols_par(X); }},
            {"colmajor_seq", [&] { return stats_colmajor_seq(XT); }},
            {"colmajor_par", [&] { return stats_colmajor_par(XT); }},
            {"transpose", [&] { const Matrix T = to_column_major(X); return ref; }},
        };

        std::FILE* f = nullptr;
        if (!csv.empty()) {
            const bool fresh = !std::filesystem::exists(csv) || std::filesystem::file_size(csv) == 0;
            f = std::fopen(csv.c_str(), "a");
            if (!f) throw std::runtime_error("cannot open " + csv);
            if (fresh) {
                std::fprintf(f, "variant,threads,schedule,chunk,N,D,median,mean,std,min,max,GBps,max_rel_diff\n");
            }
        }

        for (const Variant& v : variants) {
            if (argc > 3) {   // run only the variants named on the command line
                bool wanted = false;
                for (int a = 3; a < argc; ++a) wanted = wanted || std::strcmp(argv[a], v.name) == 0;
                if (!wanted) continue;
            }
            ColumnStats out;
            const TimingSummary t = time_runs([&] { out = v.fn(); });
            const double diff = max_rel_diff(ref, out);
            // transpose: reads X once and writes XT once, same byte count as two passes
            const double gbps = bytes / t.median / 1e9;
            print_timing(v.name, t);
            std::printf("%-18s %.1f GB/s   max relative difference vs rows_seq %.2e\n", "", gbps, diff);
            if (f) {
                std::fprintf(f, "%s,%d,%s,%d,%zu,%zu,%.6g,%.6g,%.6g,%.6g,%.6g,%.4g,%.3g\n", v.name, cfg.threads,
                             cfg.schedule.c_str(), cfg.chunk, X.rows, X.cols, t.median, t.mean, t.stddev, t.min,
                             t.max, gbps, diff);
            }
        }
        if (f) std::fclose(f);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
    return 0;
}
