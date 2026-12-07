// Numerical experiment for stage 1 (track point 4): two-pass (plain and corrected) vs Welford,
// float vs double.
// Runs every variant on the same matrix, prints the compute time, and saves each result
// (4 x D: mean, std, min, max) as <out dir>/<variant>.bin for scripts/precision_stats.py.
//
// Usage: stats_precision <matrix file> <out dir>
// Times here are single runs, only indicative; the real measurements come later.
#include <chrono>
#include <cstdio>
#include <exception>
#include <filesystem>
#include <string>
#include <vector>

#include "matrix.hpp"
#include "stats.hpp"

namespace {

void save_stats(const std::string& path, const ColumnStats& s) {
    const std::size_t D = s.mean.size();
    std::vector<double> out(4 * D);
    for (std::size_t j = 0; j < D; ++j) {
        out[0 * D + j] = s.mean[j];
        out[1 * D + j] = s.std[j];
        out[2 * D + j] = s.min[j];
        out[3 * D + j] = s.max[j];
    }
    save_matrix(path, out.data(), 4, D);
}

template <typename F>
void run(const char* name, F compute, const std::filesystem::path& out_dir) {
    const auto t0 = std::chrono::steady_clock::now();
    const ColumnStats s = compute();
    const auto t1 = std::chrono::steady_clock::now();
    std::printf("%-22s %8.4f s\n", name, std::chrono::duration<double>(t1 - t0).count());
    save_stats((out_dir / (std::string(name) + ".bin")).string(), s);
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 3) {
        std::fprintf(stderr, "usage: %s <matrix file> <out dir>\n", argv[0]);
        return 2;
    }
    try {
        const std::filesystem::path out_dir = argv[2];
        std::filesystem::create_directories(out_dir);

        const Matrix X = load_matrix(argv[1]);        // outside the timed region
        const MatrixT<float> Xf = to_float(X);        // data rounded to float, also untimed

        std::printf("N=%zu D=%zu  (data / accumulators)\n", X.rows, X.cols);
        run("two_pass_double", [&] { return stats_two_pass_seq<double, double>(X); }, out_dir);
        run("two_pass_float", [&] { return stats_two_pass_seq<float, float>(Xf); }, out_dir);
        run("two_pass_float_dacc", [&] { return stats_two_pass_seq<float, double>(Xf); }, out_dir);
        run("two_pass_corr_double", [&] { return stats_two_pass_corrected_seq<double, double>(X); }, out_dir);
        run("two_pass_corr_float", [&] { return stats_two_pass_corrected_seq<float, float>(Xf); }, out_dir);
        run("two_pass_corr_float_dacc", [&] { return stats_two_pass_corrected_seq<float, double>(Xf); }, out_dir);
        run("welford_double", [&] { return stats_welford_seq<double, double>(X); }, out_dir);
        run("welford_float", [&] { return stats_welford_seq<float, float>(Xf); }, out_dir);
        run("welford_float_dacc", [&] { return stats_welford_seq<float, double>(Xf); }, out_dir);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
    return 0;
}
