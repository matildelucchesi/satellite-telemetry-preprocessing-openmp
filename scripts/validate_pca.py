"""Validate the C++ first principal component and PCA projection.

Usage: python3 scripts/validate_pca.py <matrix file> <output prefix used with build/pca>
Reads <prefix>_pc1.bin (eigenvector + eigenvalue) and <prefix>_proj.bin (projection).

References:
  - numpy.linalg.eigh on C = Z^T Z / N, with Z = StandardScaler().fit_transform(X);
  - sklearn.decomposition.PCA(n_components=1) on Z (its explained_variance_ divides by N - 1,
    so it is rescaled by (N - 1) / N before comparing).
An eigenvector is defined up to its sign: the references are flipped to match the C++ sign.
"""

import sys

import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from matrix_io import read_matrix

TOL_VEC = 1e-9
TOL_LAMBDA = 1e-10
TOL_PROJ = 1e-8
PERIOD = 180   # rows per orbit in the synthetic data (scripts/generate_synthetic.py)


def report(name, ok, detail=""):
    print(f"{'OK  ' if ok else 'FAIL'} {name:46s} {detail}")
    return ok


def aligned(ref, got):
    """Flip ref if it points the opposite way of got."""
    return ref if float(np.dot(ref, got)) >= 0 else -ref


def main():
    if len(sys.argv) != 3:
        sys.exit(f"usage: {sys.argv[0]} <matrix file> <output prefix>")
    X = read_matrix(sys.argv[1])
    pc1 = read_matrix(sys.argv[2] + "_pc1.bin")[0]
    proj = read_matrix(sys.argv[2] + "_proj.bin")[:, 0]
    N, D = X.shape
    v, lam = pc1[:D], pc1[D]

    Z = StandardScaler().fit_transform(X)
    C = Z.T @ Z / N
    w, V = np.linalg.eigh(C)
    v_ref, lam_ref = aligned(V[:, -1], v), w[-1]

    ok = True
    ok &= report("eigenvector has length 1", abs(float(np.linalg.norm(v)) - 1) <= 1e-12,
                 f"|norm - 1| {abs(float(np.linalg.norm(v)) - 1):.1e}")
    err = float(np.abs(v - v_ref).max())
    ok &= report("eigenvector vs numpy.linalg.eigh", err <= TOL_VEC, f"max abs difference {err:.1e}")
    err = abs(lam - lam_ref) / lam_ref
    ok &= report("eigenvalue vs numpy.linalg.eigh", err <= TOL_LAMBDA,
                 f"lambda1 {lam:.10f}, relative error {err:.1e}")
    print(f"     lambda2 / lambda1 = {w[-2] / w[-1]:.4f}  (convergence speed: smaller is faster)")

    pca = PCA(n_components=1, svd_solver="full").fit(Z)
    comp = aligned(pca.components_[0], v)
    err = float(np.abs(v - comp).max())
    ok &= report("eigenvector vs sklearn PCA.components_", err <= TOL_VEC, f"max abs difference {err:.1e}")
    lam_sk = pca.explained_variance_[0] * (N - 1) / N
    err = abs(lam - lam_sk) / lam_sk
    ok &= report("eigenvalue vs sklearn PCA.explained_variance_", err <= TOL_LAMBDA, f"relative error {err:.1e}")

    err = float(np.abs(proj - Z @ v_ref).max())
    ok &= report("projection vs Z @ v (NumPy)", err <= TOL_PROJ, f"max abs difference {err:.1e}")
    sk_proj = pca.transform(Z)[:, 0]
    sk_proj = sk_proj if float(np.dot(sk_proj, proj)) >= 0 else -sk_proj
    err = float(np.abs(proj - sk_proj).max())
    ok &= report("projection vs sklearn PCA.transform", err <= TOL_PROJ, f"max abs difference {err:.1e}")

    # meaning on the synthetic data: the projection should follow the hidden orbital signal
    signal = np.sin(2 * np.pi * np.arange(N) / PERIOD)
    r = float(np.corrcoef(proj, signal)[0, 1])
    print(f"     correlation projection vs hidden orbital signal: {r:+.4f}")
    print(f"     share of total variance explained: {lam / np.trace(C):.1%}")

    print("all checks passed" if ok else "SOME CHECKS FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
