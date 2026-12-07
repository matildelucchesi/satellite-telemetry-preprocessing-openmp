#include "pca.hpp"

#include <cmath>
#include <random>
#include <stdexcept>

namespace {

// w = C v (D x D times D): one dot product per row of C, contiguous in memory.
void matvec(const Matrix& C, const double* __restrict v, double* __restrict w) {
    const std::size_t D = C.cols;
    const double* __restrict c = C.data.get();
    for (std::size_t j = 0; j < D; ++j) {
        const double* __restrict cj = c + j * D;
        double s = 0.0;
        for (std::size_t k = 0; k < D; ++k) {
            s += cj[k] * v[k];
        }
        w[j] = s;
    }
}

double norm2(const std::vector<double>& x) {
    double s = 0.0;
    for (double e : x) s += e * e;
    return std::sqrt(s);
}

}  // namespace

PowerResult power_iteration_seq(const Matrix& C, double tol, int max_iter) {
    const std::size_t D = C.cols;
    if (C.rows != D || D == 0) {
        throw std::invalid_argument("power_iteration_seq: C must be square and non-empty");
    }

    // Start vector: pseudo-random with a fixed seed (reproducible). A "nice" start such as
    // (1, 1, ..., 1) could be exactly orthogonal to the dominant eigenvector, and then the
    // method would never find it; a random vector is not, in practice.
    PowerResult r;
    r.v.resize(D);
    std::mt19937_64 gen(12345);
    std::uniform_real_distribution<double> uni(-1.0, 1.0);
    for (double& e : r.v) e = uni(gen);
    double n = norm2(r.v);
    for (double& e : r.v) e /= n;

    std::vector<double> w(D);
    for (r.iterations = 1; r.iterations <= max_iter; ++r.iterations) {
        matvec(C, r.v.data(), w.data());
        n = norm2(w);
        if (n == 0.0) {
            throw std::runtime_error("power_iteration_seq: C v = 0 (C is zero?)");
        }
        double change2 = 0.0;
        for (std::size_t j = 0; j < D; ++j) {
            const double next = w[j] / n;
            change2 += (next - r.v[j]) * (next - r.v[j]);
            r.v[j] = next;
        }
        r.change = std::sqrt(change2);
        if (r.change <= tol) break;
    }
    if (r.iterations > max_iter) r.iterations = max_iter;

    // An eigenvector is defined up to its sign (v and -v are both valid): make the
    // largest-magnitude component positive, so the result is the same in every run/version.
    std::size_t big = 0;
    for (std::size_t j = 1; j < D; ++j) {
        if (std::fabs(r.v[j]) > std::fabs(r.v[big])) big = j;
    }
    if (r.v[big] < 0.0) {
        for (double& e : r.v) e = -e;
    }

    // eigenvalue: Rayleigh quotient v^T C v (v has length 1)
    matvec(C, r.v.data(), w.data());
    r.lambda = 0.0;
    for (std::size_t j = 0; j < D; ++j) r.lambda += r.v[j] * w[j];
    return r;
}

void project_seq(const Matrix& Z, const std::vector<double>& v_in, std::vector<double>& out) {
    const std::size_t N = Z.rows;
    const std::size_t D = Z.cols;
    if (v_in.size() != D || out.size() != N) {
        throw std::invalid_argument("project_seq: sizes do not match");
    }
    const double* __restrict z = Z.data.get();
    const double* __restrict v = v_in.data();
    double* __restrict p = out.data();
    for (std::size_t i = 0; i < N; ++i) {
        const double* __restrict row = z + i * D;
        double s = 0.0;
        for (std::size_t j = 0; j < D; ++j) {
            s += row[j] * v[j];
        }
        p[i] = s;
    }
}
