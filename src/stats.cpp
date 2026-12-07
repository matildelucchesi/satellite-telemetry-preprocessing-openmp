#include "stats.hpp"

#include <cmath>

namespace {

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
    for (std::size_t i = 0; i < N; ++i) {
        const T* __restrict row = x + i * D;
        for (std::size_t j = 0; j < D; ++j) {
            const Acc d = Acc(row[j]) - mean[j];
            q[j] += d * d;
            if constexpr (Corrected) {   // decided at compile time: no test in the loop
                c[j] += d;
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
