#include "stats.hpp"
#include "simd.hpp"

#include <cmath>
#include <vector>

namespace {

// One step of Kahan (compensated) summation: sum += value, where comp carries the part of the
// previous additions lost to rounding. Written out plainly: without -ffast-math the compiler
// may not simplify (t - sum) - y to 0, and "omp simd" vectorizes across columns, so the order
// of the operations of each column is kept.
template <typename Acc>
inline void kahan_add(Acc& sum, Acc& comp, Acc value) {
    const Acc y = value - comp;
    const Acc t = sum + y;
    comp = (t - sum) - y;
    sum = t;
}

// Copy the accumulators (type Acc) into the double results.
template <typename Acc>
std::vector<double> to_double(const std::vector<Acc>& v) {
    return std::vector<double>(v.begin(), v.end());
}

// Two-pass statistics. With Corrected = true, pass 2 also accumulates c = sum of (x - mean),
// which would be exactly 0 if the mean were exact: what is left is the rounding error of the
// mean, used to correct both the mean and the variance (Chan, Golub, LeVeque, 1983):
//     mean_corrected = mean + c / N
//     var            = (sum of (x - mean)^2  -  c^2 / N) / N
//
// In the corrected version the two sums of pass 2 use compensated (Kahan) summation. Reason,
// found on the ESA data: after zero-order-hold resampling a column holds long runs of identical
// values (column 60 of 2005: 122 changes in 1 051 200 rows), so the rounding errors of a plain
// running sum all go the same way instead of cancelling, and the correction c / N itself had a
// relative error of 1.6e-11 (the plain mean of pass 1 was exact). Kahan summation keeps the
// rounding error of each addition in a second variable and adds it back at the next step:
// mean and std then match the correctly rounded values. Cost: 3 more additions per sum, in a
// loop limited by memory bandwidth (see notes, stage 1).
template <typename T, typename Acc, bool Corrected>
ColumnStats two_pass_impl(const MatrixT<T>& X) {
    const std::size_t N = X.rows;
    const std::size_t D = X.cols;
    const T* __restrict x = X.data.get();

    std::vector<Acc> sum(D, Acc(0));
    std::vector<Acc> sq(D, Acc(0));
    std::vector<Acc> corr(D, Acc(0));   // used only when Corrected
    // start min and max from the first row, so no special "infinity" values are needed
    std::vector<T> mn(x, x + D);
    std::vector<T> mx(x, x + D);

    Acc* __restrict s = sum.data();
    T* __restrict lo = mn.data();
    T* __restrict hi = mx.data();

    // pass 1: outer loop on rows, inner loop on columns (contiguous in memory)
    for (std::size_t i = 0; i < N; ++i) {
        const T* __restrict row = x + i * D;
        for (std::size_t j = 0; j < D; ++j) {
            const T v = row[j];
            s[j] += Acc(v);
            lo[j] = v < lo[j] ? v : lo[j];
            hi[j] = v > hi[j] ? v : hi[j];
        }
    }
    const Acc inv_n = Acc(1) / Acc(N);
    for (std::size_t j = 0; j < D; ++j) {
        s[j] *= inv_n;   // now sum holds the means
    }

    // pass 2: sum of squared distances from the mean (and, if corrected, of the distances)
    Acc* __restrict mean = sum.data();
    Acc* __restrict q = sq.data();
    Acc* __restrict c = corr.data();
    std::vector<Acc> comp_q(D, Acc(0)), comp_c(D, Acc(0));   // Kahan: lost low-order parts
    Acc* __restrict kq = comp_q.data();
    Acc* __restrict kc = comp_c.data();
    for (std::size_t i = 0; i < N; ++i) {
        const T* __restrict row = x + i * D;
        for (std::size_t j = 0; j < D; ++j) {
            const Acc d = Acc(row[j]) - mean[j];
            if constexpr (Corrected) {   // decided at compile time: no test in the loop
                kahan_add(q[j], kq[j], d * d);
                kahan_add(c[j], kc[j], d);
            } else {
                q[j] += d * d;
            }
        }
    }
    for (std::size_t j = 0; j < D; ++j) {
        Acc ss = q[j];
        if constexpr (Corrected) {
            ss -= c[j] * c[j] * inv_n;
            ss = ss > Acc(0) ? ss : Acc(0);   // guard against a tiny negative from rounding
            mean[j] += c[j] * inv_n;
        }
        q[j] = std::sqrt(ss * inv_n);   // now sq holds the standard deviations
    }

    return {to_double(sum), to_double(sq), to_double(mn), to_double(mx)};
}

}  // namespace

template <typename T, typename Acc>
ColumnStats stats_two_pass_seq(const MatrixT<T>& X) {
    return two_pass_impl<T, Acc, false>(X);
}

template <typename T, typename Acc>
ColumnStats stats_two_pass_corrected_seq(const MatrixT<T>& X) {
    return two_pass_impl<T, Acc, true>(X);
}

template <typename T, typename Acc>
ColumnStats stats_welford_seq(const MatrixT<T>& X) {
    const std::size_t N = X.rows;
    const std::size_t D = X.cols;
    const T* __restrict x = X.data.get();

    std::vector<Acc> mean(D, Acc(0));
    std::vector<Acc> m2(D, Acc(0));
    std::vector<T> mn(x, x + D);
    std::vector<T> mx(x, x + D);

    Acc* __restrict mu = mean.data();
    Acc* __restrict q = m2.data();
    T* __restrict lo = mn.data();
    T* __restrict hi = mx.data();

    for (std::size_t i = 0; i < N; ++i) {
        // every column has seen the same number of values (i + 1): one division per row,
        // then a multiplication per element instead of a division per element
        const Acc inv_count = Acc(1) / Acc(i + 1);
        const T* __restrict row = x + i * D;
        for (std::size_t j = 0; j < D; ++j) {
            const T v = row[j];
            const Acc delta = Acc(v) - mu[j];
            mu[j] += delta * inv_count;
            q[j] += delta * (Acc(v) - mu[j]);   // uses the updated mean
            lo[j] = v < lo[j] ? v : lo[j];
            hi[j] = v > hi[j] ? v : hi[j];
        }
    }
    const Acc inv_n = Acc(1) / Acc(N);
    for (std::size_t j = 0; j < D; ++j) {
        q[j] = std::sqrt(q[j] * inv_n);   // now m2 holds the standard deviations
    }

    return {to_double(mean), to_double(m2), to_double(mn), to_double(mx)};
}

ColumnStats stats_two_pass_corrected_par(const Matrix& X) {
    const std::size_t N = X.rows;
    const std::size_t D = X.cols;
    const double* __restrict x = X.data.get();

    std::vector<double> sum(D, 0.0);
    std::vector<double> sq(D, 0.0);
    std::vector<double> corr(D, 0.0);
    std::vector<double> mn(x, x + D);
    std::vector<double> mx(x, x + D);

    // plain pointers: the OpenMP array-section syntax s[:D] needs a pointer, not a vector
    double* s = sum.data();
    double* lo = mn.data();
    double* hi = mx.data();
    double* q = sq.data();
    double* c = corr.data();
    const double inv_n = 1.0 / double(N);

    // one parallel region for both passes: threads are created once
    #pragma omp parallel
    {
        // pass 1: each thread gets a share of the rows and private copies of s, lo, hi
        // (initialised to 0, +inf, -inf); they are combined into the shared arrays at the end
        #pragma omp for schedule(runtime) reduction(+ : s[:D]) reduction(min : lo[:D]) reduction(max : hi[:D])
        for (std::size_t i = 0; i < N; ++i) {
            const double* __restrict row = x + i * D;
            OMP_SIMD
            for (std::size_t j = 0; j < D; ++j) {
                const double v = row[j];
                s[j] += v;
                lo[j] = v < lo[j] ? v : lo[j];
                hi[j] = v > hi[j] ? v : hi[j];
            }
        }
        // implicit barrier: all sums are combined before anyone computes the means

        // D values only: one thread does it, the others wait at the end of single
        #pragma omp single
        for (std::size_t j = 0; j < D; ++j) {
            s[j] *= inv_n;   // now sum holds the means
        }

        // pass 2: squared distances and distances from the mean, with Kahan summation (see
        // two_pass_impl). The reduction gives each thread private q and c; the compensations
        // are private too (one pair of arrays per thread, padded by 8 doubles = 64 B on both
        // sides so that two threads never write the same cache line: no false sharing). The
        // compensation left at the end of each thread is dropped: it is one rounding error of
        // that thread's partial sum, not N of them.
        const double* mean = s;
        std::vector<double> comp(2 * D + 24, 0.0);
        double* __restrict kq = comp.data() + 8;
        double* __restrict kc = comp.data() + D + 16;
        #pragma omp for schedule(runtime) reduction(+ : q[:D], c[:D])
        for (std::size_t i = 0; i < N; ++i) {
            const double* __restrict row = x + i * D;
            OMP_SIMD
            for (std::size_t j = 0; j < D; ++j) {
                const double d = row[j] - mean[j];
                kahan_add(q[j], kq[j], d * d);
                kahan_add(c[j], kc[j], d);
            }
        }
    }

    // correction: D values, sequential
    for (std::size_t j = 0; j < D; ++j) {
        double ss = q[j] - c[j] * c[j] * inv_n;
        ss = ss > 0.0 ? ss : 0.0;
        s[j] += c[j] * inv_n;
        q[j] = std::sqrt(ss * inv_n);
    }

    return {sum, sq, mn, mx};
}

// Explicit instantiations: the only combinations used by the programs.
template ColumnStats stats_two_pass_seq<double, double>(const MatrixT<double>&);
template ColumnStats stats_two_pass_seq<float, float>(const MatrixT<float>&);
template ColumnStats stats_two_pass_seq<float, double>(const MatrixT<float>&);
template ColumnStats stats_two_pass_corrected_seq<double, double>(const MatrixT<double>&);
template ColumnStats stats_two_pass_corrected_seq<float, float>(const MatrixT<float>&);
template ColumnStats stats_two_pass_corrected_seq<float, double>(const MatrixT<float>&);
template ColumnStats stats_welford_seq<double, double>(const MatrixT<double>&);
template ColumnStats stats_welford_seq<float, float>(const MatrixT<float>&);
template ColumnStats stats_welford_seq<float, double>(const MatrixT<float>&);
