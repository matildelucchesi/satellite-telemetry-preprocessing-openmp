#include "column_sums.hpp"
#include "simd.hpp"

#include <omp.h>

#include <algorithm>
#include <vector>

void colsum_seq(const Matrix& X, double* out) {
    const std::size_t N = X.rows;
    const std::size_t D = X.cols;
    const double* __restrict x = X.data.get();
    double* __restrict s = out;
    std::fill(s, s + D, 0.0);
    for (std::size_t i = 0; i < N; ++i) {
        const double* __restrict row = x + i * D;
        for (std::size_t j = 0; j < D; ++j) {
            s[j] += row[j];
        }
    }
}

void colsum_reduction(const Matrix& X, double* out) {
    const std::size_t N = X.rows;
    const std::size_t D = X.cols;
    const double* __restrict x = X.data.get();
    double* s = out;
    std::fill(s, s + D, 0.0);
    #pragma omp parallel for schedule(runtime) reduction(+ : s[:D])
    for (std::size_t i = 0; i < N; ++i) {
        const double* __restrict row = x + i * D;
        OMP_SIMD
        for (std::size_t j = 0; j < D; ++j) {
            s[j] += row[j];
        }
    }
}

void colsum_local_critical(const Matrix& X, double* out) {
    const std::size_t N = X.rows;
    const std::size_t D = X.cols;
    const double* __restrict x = X.data.get();
    std::fill(out, out + D, 0.0);
    #pragma omp parallel
    {
        // declared inside the parallel region -> private: one array per thread,
        // allocated by that thread (glibc gives each thread its own heap area)
        std::vector<double> local(D, 0.0);
        double* __restrict l = local.data();

        // nowait: a thread that finishes its rows goes straight to the combination step
        #pragma omp for schedule(runtime) nowait
        for (std::size_t i = 0; i < N; ++i) {
            const double* __restrict row = x + i * D;
            OMP_SIMD
            for (std::size_t j = 0; j < D; ++j) {
                l[j] += row[j];
            }
        }

        #pragma omp critical
        for (std::size_t j = 0; j < D; ++j) {
            out[j] += l[j];
        }
    }
}

void colsum_local_atomic(const Matrix& X, double* out) {
    const std::size_t N = X.rows;
    const std::size_t D = X.cols;
    const double* __restrict x = X.data.get();
    std::fill(out, out + D, 0.0);
    #pragma omp parallel
    {
        std::vector<double> local(D, 0.0);
        double* __restrict l = local.data();

        #pragma omp for schedule(runtime) nowait
        for (std::size_t i = 0; i < N; ++i) {
            const double* __restrict row = x + i * D;
            OMP_SIMD
            for (std::size_t j = 0; j < D; ++j) {
                l[j] += row[j];
            }
        }

        for (std::size_t j = 0; j < D; ++j) {
            #pragma omp atomic
            out[j] += l[j];
        }
    }
}

void colsum_atomic_every(const Matrix& X, double* out) {
    const std::size_t N = X.rows;
    const std::size_t D = X.cols;
    const double* __restrict x = X.data.get();
    std::fill(out, out + D, 0.0);
    #pragma omp parallel for schedule(runtime)
    for (std::size_t i = 0; i < N; ++i) {
        const double* __restrict row = x + i * D;
        for (std::size_t j = 0; j < D; ++j) {
            #pragma omp atomic
            out[j] += row[j];
        }
    }
}

namespace {

// Shared partial sums: thread t, column j -> partial[t * tstride + j * jstride].
// After the loop, the T blocks are added into out.
void colsum_shared(const Matrix& X, double* out, std::size_t tstride, std::size_t jstride,
                   std::size_t total) {
    const std::size_t N = X.rows;
    const std::size_t D = X.cols;
    const double* __restrict x = X.data.get();
    const std::size_t T = std::size_t(omp_get_max_threads());

    // one shared block, 64-byte aligned (allocate_matrix), zeroed
    MatrixT<double> buffer = allocate_matrix<double>(1, total);
    double* partial = buffer.data.get();
    std::fill(partial, partial + total, 0.0);

    std::size_t used = T;   // threads actually started (can be fewer than T)
    #pragma omp parallel
    {
        const std::size_t t = std::size_t(omp_get_thread_num());
        #pragma omp single nowait
        used = std::size_t(omp_get_num_threads());

        double* __restrict acc = partial + t * tstride;
        if (jstride == 1) {
            #pragma omp for schedule(runtime)
            for (std::size_t i = 0; i < N; ++i) {
                const double* __restrict row = x + i * D;
                OMP_SIMD
                for (std::size_t j = 0; j < D; ++j) {
                    acc[j] += row[j];
                }
            }
        } else {
            #pragma omp for schedule(runtime)
            for (std::size_t i = 0; i < N; ++i) {
                const double* __restrict row = x + i * D;
                OMP_SIMD
                for (std::size_t j = 0; j < D; ++j) {
                    acc[j * jstride] += row[j];
                }
            }
        }
    }

    std::fill(out, out + D, 0.0);
    for (std::size_t t = 0; t < used; ++t) {
        for (std::size_t j = 0; j < D; ++j) {
            out[j] += partial[t * tstride + j * jstride];
        }
    }
}

}  // namespace

void colsum_shared_interleaved(const Matrix& X, double* out) {
    const std::size_t T = std::size_t(omp_get_max_threads());
    colsum_shared(X, out, 1, T, X.cols * T);
}

void colsum_shared_packed(const Matrix& X, double* out) {
    const std::size_t T = std::size_t(omp_get_max_threads());
    colsum_shared(X, out, X.cols, 1, X.cols * T);
}

void colsum_shared_padded(const Matrix& X, double* out) {
    const std::size_t T = std::size_t(omp_get_max_threads());
    const std::size_t per_line = kCacheLine / sizeof(double);              // 8 doubles
    const std::size_t S = (X.cols + per_line - 1) / per_line * per_line;   // round up
    colsum_shared(X, out, S, 1, S * T);
}

namespace {

// One lock per 64-byte cache line (alignas pads the struct to 64 bytes).
struct alignas(64) PaddedLock {
    omp_lock_t lock;
};

// D locks, initialised here and destroyed when the object goes out of scope.
class ColumnLocks {
public:
    explicit ColumnLocks(std::size_t n) : locks_(n) {
        for (PaddedLock& l : locks_) omp_init_lock(&l.lock);
    }
    ~ColumnLocks() {
        for (PaddedLock& l : locks_) omp_destroy_lock(&l.lock);
    }
    ColumnLocks(const ColumnLocks&) = delete;
    ColumnLocks& operator=(const ColumnLocks&) = delete;
    omp_lock_t* operator[](std::size_t j) { return &locks_[j].lock; }

private:
    std::vector<PaddedLock> locks_;
};

}  // namespace

void colsum_lock_coarse(const Matrix& X, double* out) {
    const std::size_t N = X.rows;
    const std::size_t D = X.cols;
    const double* __restrict x = X.data.get();
    std::fill(out, out + D, 0.0);
    ColumnLocks lock(1);   // one lock for the whole result
    #pragma omp parallel
    {
        std::vector<double> local(D, 0.0);
        double* __restrict l = local.data();

        #pragma omp for schedule(runtime) nowait
        for (std::size_t i = 0; i < N; ++i) {
            const double* __restrict row = x + i * D;
            OMP_SIMD
            for (std::size_t j = 0; j < D; ++j) {
                l[j] += row[j];
            }
        }

        omp_set_lock(lock[0]);
        for (std::size_t j = 0; j < D; ++j) {
            out[j] += l[j];
        }
        omp_unset_lock(lock[0]);
    }
}

void colsum_lock_fine(const Matrix& X, double* out) {
    const std::size_t N = X.rows;
    const std::size_t D = X.cols;
    const double* __restrict x = X.data.get();
    std::fill(out, out + D, 0.0);
    ColumnLocks lock(D);   // one lock per column
    #pragma omp parallel
    {
        std::vector<double> local(D, 0.0);
        double* __restrict l = local.data();

        #pragma omp for schedule(runtime) nowait
        for (std::size_t i = 0; i < N; ++i) {
            const double* __restrict row = x + i * D;
            OMP_SIMD
            for (std::size_t j = 0; j < D; ++j) {
                l[j] += row[j];
            }
        }

        // thread t starts at column t * D / T and wraps around
        const std::size_t T = std::size_t(omp_get_num_threads());
        const std::size_t first = std::size_t(omp_get_thread_num()) * D / T;
        for (std::size_t k = 0; k < D; ++k) {
            const std::size_t j = (first + k) % D;
            omp_set_lock(lock[j]);
            out[j] += l[j];
            omp_unset_lock(lock[j]);
        }
    }
}

void colsum_lock_every(const Matrix& X, double* out) {
    const std::size_t N = X.rows;
    const std::size_t D = X.cols;
    const double* __restrict x = X.data.get();
    std::fill(out, out + D, 0.0);
    ColumnLocks lock(D);
    #pragma omp parallel for schedule(runtime)
    for (std::size_t i = 0; i < N; ++i) {
        const double* __restrict row = x + i * D;
        for (std::size_t j = 0; j < D; ++j) {
            omp_set_lock(lock[j]);
            out[j] += row[j];
            omp_unset_lock(lock[j]);
        }
    }
}
