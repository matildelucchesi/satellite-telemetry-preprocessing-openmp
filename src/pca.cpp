#include "pca.hpp"
#include "simd.hpp"

#include <cmath>
#include <random>
#include <stdexcept>

namespace {

// Dot product of two contiguous vectors, used by every version (sequential and parallel).
// Without permission the compiler must add the products in order, one after the other, and
// cannot use SIMD for the sum (floating-point addition is not associative).
// "omp simd reduction(+ : s)" gives that permission: 4 partial sums in one AVX2 register,
// added together at the end. The sum order changes, so results differ in the last digits from a
// strictly ordered loop; both versions use this function, so they agree with each other.
inline double dot(const double* __restrict a, const double* __restrict b, std::size_t n) {
    double s = 0.0;
    OMP_SIMD_REDUCTION(+ : s)
    for (std::size_t k = 0; k < n; ++k) {
        s += a[k] * b[k];
    }
    return s;
}

// w = C v (D x D times D): one dot product per row of C, contiguous in memory.
void matvec(const Matrix& C, const double* __restrict v, double* __restrict w) {
    const std::size_t D = C.cols;
    const double* __restrict c = C.data.get();
    for (std::size_t j = 0; j < D; ++j) {
        w[j] = dot(c + j * D, v, D);
    }
}

double norm2(const std::vector<double>& x) {
    double s = 0.0;
    for (double e : x) s += e * e;
    return std::sqrt(s);
}

// Random start vector with a fixed seed, length 1 (same for every version).
std::vector<double> start_vector(std::size_t D) {
    // Pseudo-random with a fixed seed (reproducible). A "nice" start such as (1, 1, ..., 1)
    // could be exactly orthogonal to the dominant eigenvector, and then the method would never
    // find it; a random vector is not, in practice.
    std::vector<double> v(D);
    std::mt19937_64 gen(12345);
    std::uniform_real_distribution<double> uni(-1.0, 1.0);
    for (double& e : v) e = uni(gen);
    const double n = norm2(v);
    for (double& e : v) e /= n;
    return v;
}

// Make the largest-magnitude component positive, then compute the eigenvalue as the Rayleigh
// quotient v^T C v (v has length 1). Shared by both versions.
void fix_sign_and_eigenvalue(const Matrix& C, PowerResult& r) {
    // An eigenvector is defined up to its sign (v and -v are both valid): make the
    // largest-magnitude component positive, so the result is the same in every run/version.
    const std::size_t D = r.v.size();
    std::size_t big = 0;
    for (std::size_t j = 1; j < D; ++j) {
        if (std::fabs(r.v[j]) > std::fabs(r.v[big])) big = j;
    }
    if (r.v[big] < 0.0) {
        for (double& e : r.v) e = -e;
    }
    std::vector<double> w(D);
    matvec(C, r.v.data(), w.data());
    r.lambda = dot(r.v.data(), w.data(), D);
}

}  // namespace

PowerResult power_iteration_seq(const Matrix& C, double tol, int max_iter) {
    const std::size_t D = C.cols;
    if (C.rows != D || D == 0) {
        throw std::invalid_argument("power_iteration_seq: C must be square and non-empty");
    }

    PowerResult r;
    r.v = start_vector(D);
    std::vector<double> w(D);
    for (r.iterations = 1; r.iterations <= max_iter; ++r.iterations) {
        matvec(C, r.v.data(), w.data());
        const double n = norm2(w);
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

    fix_sign_and_eigenvalue(C, r);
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
        p[i] = dot(z + i * D, v, D);
    }
}

PowerResult power_iteration_par(const Matrix& C, double tol, int max_iter) {
    const std::size_t D = C.cols;
    if (C.rows != D || D == 0) {
        throw std::invalid_argument("power_iteration_par: C must be square and non-empty");
    }
    PowerResult r;
    r.v = start_vector(D);
    std::vector<double> w_vec(D);
    double* __restrict v = r.v.data();
    double* __restrict w = w_vec.data();
    const double* __restrict c = C.data.get();

    // shared between threads: the two sums of each step and the outcome
    double norm_sq = 0.0;
    double change_sq = 0.0;
    int iterations = 0;
    bool zero_vector = false;

    // ONE parallel region for the whole method: the threads are created once, and every
    // thread runs the same loop over the steps. Inside a step, three omp for loops share the
    // work; the implicit barrier at the end of each one separates the phases.
    #pragma omp parallel
    for (int it = 1; it <= max_iter; ++it) {
        // phase 1: w = C v, rows of C shared among threads (each w[j] has a single writer)
        #pragma omp for schedule(static)
        for (std::size_t j = 0; j < D; ++j) {
            w[j] = dot(c + j * D, v, D);
        }
        // barrier: all of w is ready

        // phase 2: ||w||^2 as a reduction into the shared norm_sq (zeroed beforehand)
        #pragma omp for schedule(static) reduction(+ : norm_sq)
        for (std::size_t j = 0; j < D; ++j) {
            norm_sq += w[j] * w[j];
        }
        // barrier: norm_sq is complete, every thread reads the same value
        if (norm_sq == 0.0) {   // same decision in every thread -> all leave together
            #pragma omp single
            zero_vector = true;   // written by one thread only (no race)
            break;
        }
        const double n = std::sqrt(norm_sq);

        // phase 3: normalise and measure the change, again with a reduction
        #pragma omp for schedule(static) reduction(+ : change_sq)
        for (std::size_t j = 0; j < D; ++j) {
            const double next = w[j] / n;
            change_sq += (next - v[j]) * (next - v[j]);
            v[j] = next;   // only thread owning j reads and writes v[j] in this phase
        }
        // barrier: v and change_sq are complete
        const bool stop = std::sqrt(change_sq) <= tol;   // same decision in every thread

        // every thread has read norm_sq and change_sq: only now can they be reset
        #pragma omp barrier
        #pragma omp single
        {
            iterations = it;
            r.change = std::sqrt(change_sq);
            norm_sq = 0.0;
            change_sq = 0.0;
        }
        // implicit barrier at the end of single: the reset is visible before the next step
        if (stop) break;
    }
    if (zero_vector) {
        throw std::runtime_error("power_iteration_par: C v = 0 (C is zero?)");
    }
    r.iterations = iterations;
    fix_sign_and_eigenvalue(C, r);   // D values: sequential
    return r;
}

void project_par(const Matrix& Z, const std::vector<double>& v_in, std::vector<double>& out) {
    const std::size_t N = Z.rows;
    const std::size_t D = Z.cols;
    if (v_in.size() != D || out.size() != N) {
        throw std::invalid_argument("project_par: sizes do not match");
    }
    const double* __restrict z = Z.data.get();
    const double* __restrict v = v_in.data();
    double* __restrict p = out.data();
    // rows independent: each p[i] has a single writer, the same dot product as the sequential
    // version -> identical result
    #pragma omp parallel for schedule(runtime)
    for (std::size_t i = 0; i < N; ++i) {
        p[i] = dot(z + i * D, v, D);
    }
}
