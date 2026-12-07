// Reduction strategies benchmark: time every column-sum variant (2 warm-up runs discarded,
// 5 timed runs), check it against the sequential sum, optionally append the results to a CSV.
//
// Usage: reduction_variants <matrix file> [csv file] [variant ...]
//   with no variant names, all variants are run.
// Threads and schedule come from the environment: OMP_NUM_THREADS, OMP_SCHEDULE.
// CSV columns: variant,threads,schedule,chunk,N,D,median,mean,std,min,max,max_rel_diff
#include <omp.h>

#include <cmath>
#include <cstdio>
#include <cstring>
#include <exception>
#include <filesystem>
#include <string>
#include <vector>

#include "column_sums.hpp"
#include "matrix.hpp"
#include "timing.hpp"

namespace {

struct Variant {
    const char* name;
    void (*fn)(const Matrix&, double*);
};

const Variant kVariants[] = {
    {"seq", colsum_seq},
    {"reduction", colsum_reduction},
    {"local_critical", colsum_local_critical},
    {"local_atomic", colsum_local_atomic},
    {"atomic_every", colsum_atomic_every},
    {"shared_interleaved", colsum_shared_interleaved},
    {"shared_packed", colsum_shared_packed},
    {"shared_padded", colsum_shared_padded},
};

const char* schedule_name(omp_sched_t kind) {
    switch (int(kind) & ~int(omp_sched_monotonic)) {
        case omp_sched_static: return "static";
        case omp_sched_dynamic: return "dynamic";
        case omp_sched_guided: return "guided";
        default: return "auto";
    }
}

double max_rel_diff(const std::vector<double>& ref, const std::vector<double>& v) {
    double worst = 0.0;
    for (std::size_t j = 0; j < ref.size(); ++j) {
        const double scale = std::fmax(std::fabs(ref[j]), 1e-300);
        worst = std::fmax(worst, std::fabs(ref[j] - v[j]) / scale);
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
        const Matrix X = load_matrix(argv[1]);   // I/O: outside the timed region
        const std::string csv = argc >= 3 ? argv[2] : "";

        omp_sched_t kind;
        int chunk;
        omp_get_schedule(&kind, &chunk);
        const int threads = omp_get_max_threads();
        std::printf("N=%zu D=%zu threads=%d schedule=%s,%d\n", X.rows, X.cols, threads,
                    schedule_name(kind), chunk);

        std::vector<double> ref(X.cols);
        colsum_seq(X, ref.data());

        std::FILE* f = nullptr;
        if (!csv.empty()) {
            const bool fresh = !std::filesystem::exists(csv) || std::filesystem::file_size(csv) == 0;
            f = std::fopen(csv.c_str(), "a");
            if (!f) throw std::runtime_error("cannot open " + csv);
            if (fresh) {
                std::fprintf(f, "variant,threads,schedule,chunk,N,D,median,mean,std,min,max,max_rel_diff\n");
            }
        }

        for (const Variant& v : kVariants) {
            if (argc > 3) {   // run only the variants named on the command line
                bool wanted = false;
                for (int a = 3; a < argc; ++a) wanted = wanted || std::strcmp(argv[a], v.name) == 0;
                if (!wanted) continue;
            }
            std::vector<double> out(X.cols);
            const TimingSummary t = time_runs([&] { v.fn(X, out.data()); });
            const double diff = max_rel_diff(ref, out);
            print_timing(v.name, t);
            std::printf("%-18s max relative difference vs sequential %.2e\n", "", diff);
            if (f) {
                std::fprintf(f, "%s,%d,%s,%d,%zu,%zu,%.6g,%.6g,%.6g,%.6g,%.6g,%.3g\n", v.name, threads,
                             schedule_name(kind), chunk, X.rows, X.cols, t.median, t.mean, t.stddev,
                             t.min, t.max, diff);
            }
        }
        if (f) std::fclose(f);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
    return 0;
}
