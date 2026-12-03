// Load a matrix file and print its shape and a few elements with full precision,
// to compare with the same elements read by NumPy (scripts/check_load.py).
#include <cstdint>
#include <cstdio>
#include <exception>

#include "matrix.hpp"

int main(int argc, char** argv) {
    if (argc != 2) {
        std::fprintf(stderr, "usage: %s <matrix file>\n", argv[0]);
        return 2;
    }
    try {
        const Matrix m = load_matrix(argv[1]);
        const auto address = reinterpret_cast<std::uintptr_t>(m.data.get());

        std::printf("N=%zu D=%zu aligned64=%s\n", m.rows, m.cols, address % kCacheLine == 0 ? "yes" : "no");
        const std::size_t last_row = m.rows - 1;
        const std::size_t last_col = m.cols - 1;
        const std::size_t picks[][2] = {
            {0, 0}, {0, 1}, {0, 2}, {0, last_col}, {last_row / 2, 5}, {last_row, 1}, {last_row, last_col}};
        for (const auto& p : picks) {
            std::printf("X[%zu][%zu] = %.17g\n", p[0], p[1], m.at(p[0], p[1]));
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
    return 0;
}
