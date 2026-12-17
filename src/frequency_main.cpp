// Effective clock frequency of the cores, measured from a chain of dependent integer additions.
//
// Each addition needs the result of the previous one, so the chain runs at exactly one addition
// per clock cycle: additions per second = cycles per second = frequency. The addend is a register
// (`add reg, reg`): with an immediate (`add $1`) recent Intel cores fuse consecutive additions and
// the count would be wrong (we measured "14.8 GHz" that way). 20 additions per loop iteration hide
// the loop counter and the jump.
//
// Every thread runs the chain at the same time (all cores busy, as during the measurements), and
// the program prints the frequency of each thread and their median, min and max.
//
// Usage: frequency [million iterations, default 200] [csv file]
// Threads: OMP_NUM_THREADS. CSV columns: threads,median_GHz,min_GHz,max_GHz
#include <omp.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <vector>

namespace {

constexpr int kAddsPerIteration = 20;

// Runs `iterations` x 20 dependent additions; returns the final value so nothing is optimised away.
std::uint64_t add_chain(std::uint64_t iterations) {
    std::uint64_t acc = 0;
    const std::uint64_t one = 1;
    asm volatile(
        "1:\n\t"
        "add %[one], %[acc]\n\t" "add %[one], %[acc]\n\t" "add %[one], %[acc]\n\t" "add %[one], %[acc]\n\t"
        "add %[one], %[acc]\n\t" "add %[one], %[acc]\n\t" "add %[one], %[acc]\n\t" "add %[one], %[acc]\n\t"
        "add %[one], %[acc]\n\t" "add %[one], %[acc]\n\t" "add %[one], %[acc]\n\t" "add %[one], %[acc]\n\t"
        "add %[one], %[acc]\n\t" "add %[one], %[acc]\n\t" "add %[one], %[acc]\n\t" "add %[one], %[acc]\n\t"
        "add %[one], %[acc]\n\t" "add %[one], %[acc]\n\t" "add %[one], %[acc]\n\t" "add %[one], %[acc]\n\t"
        "dec %[n]\n\t"
        "jnz 1b\n\t"
        : [acc] "+r"(acc), [n] "+r"(iterations)
        : [one] "r"(one)
        : "cc");
    return acc;
}

}  // namespace

int main(int argc, char** argv) {
    const std::uint64_t iterations = (argc > 1 ? std::strtoull(argv[1], nullptr, 10) : 200) * 1000000ull;
    const char* csv = argc > 2 ? argv[2] : nullptr;
    const int threads = omp_get_max_threads();
    std::vector<double> ghz(threads, 0.0);
    std::uint64_t check = 0;

    add_chain(iterations / 10);   // warm-up: lets the cores leave their idle frequency
    #pragma omp parallel reduction(+ : check)
    {
        add_chain(iterations / 10);   // warm-up of every thread
        #pragma omp barrier
        const auto t0 = std::chrono::steady_clock::now();
        check += add_chain(iterations);
        const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        ghz[omp_get_thread_num()] = double(iterations) * kAddsPerIteration / s / 1e9;
    }
    if (check != std::uint64_t(threads) * iterations * kAddsPerIteration) {
        std::fprintf(stderr, "error: wrong chain result\n");
        return 1;
    }

    std::vector<double> sorted(ghz);
    std::sort(sorted.begin(), sorted.end());
    const double median = threads % 2 ? sorted[threads / 2] : 0.5 * (sorted[threads / 2 - 1] + sorted[threads / 2]);
    std::printf("threads %2d  frequency (GHz): median %.2f  min %.2f  max %.2f   per thread:", threads, median,
                sorted.front(), sorted.back());
    for (double g : ghz) std::printf(" %.2f", g);
    std::printf("\n");

    if (csv) {
        const bool fresh = !std::filesystem::exists(csv) || std::filesystem::file_size(csv) == 0;
        std::FILE* f = std::fopen(csv, "a");
        if (!f) {
            std::fprintf(stderr, "cannot open %s\n", csv);
            return 1;
        }
        if (fresh) std::fprintf(f, "threads,median_GHz,min_GHz,max_GHz\n");
        std::fprintf(f, "%d,%.3f,%.3f,%.3f\n", threads, median, sorted.front(), sorted.back());
        std::fclose(f);
    }
    return 0;
}
