"""Validate the C++ covariance of the z-scored data against NumPy.

Usage: python3 scripts/validate_covariance.py <matrix file> <covariance file written by build/covariance>

References:
  - Z = StandardScaler().fit_transform(X), then Z^T Z / N computed by NumPy (BLAS);
  - numpy.corrcoef on the original data (the covariance of z-scored data is the correlation).
"""

import sys

import numpy as np
from sklearn.preprocessing import StandardScaler

from matrix_io import read_matrix

TOL = 1e-10   # the entries are correlations, between -1 and 1


def report(name, ok, detail=""):
    print(f"{'OK  ' if ok else 'FAIL'} {name:46s} {detail}")
    return ok


def main():
    if len(sys.argv) != 3:
        sys.exit(f"usage: {sys.argv[0]} <matrix file> <covariance file>")
    X = read_matrix(sys.argv[1])
    C = read_matrix(sys.argv[2])
    N, D = X.shape
    if C.shape != (D, D):
        sys.exit(f"covariance has shape {C.shape}, expected ({D}, {D})")

    Z = StandardScaler().fit_transform(X)
    ref = Z.T @ Z / N
    const = X.std(axis=0) == 0
    keep = ~const

    ok = True
    err = float(np.abs(C - ref).max())
    ok &= report("covariance vs Z^T Z / N (NumPy)", err <= TOL, f"max abs difference {err:.1e}")
    corr = np.corrcoef(X[:, keep], rowvar=False)
    err = float(np.abs(C[np.ix_(keep, keep)] - corr).max())
    ok &= report("covariance vs numpy.corrcoef (non-constant cols)", err <= TOL, f"max abs difference {err:.1e}")
    ok &= report("symmetric", bool((C == C.T).all()))
    diag = np.diag(C)[keep]
    ok &= report("diagonal = 1 on non-constant columns", float(np.abs(diag - 1).max()) <= TOL,
                 f"max |C[j][j] - 1| {float(np.abs(diag - 1).max()):.1e}")
    ok &= report(f"constant columns {np.flatnonzero(const).tolist()}: row and column exactly 0",
                 bool((C[const, :] == 0).all() and (C[:, const] == 0).all()))

    # what the synthetic data should show: the group 2..11 strongly correlated, the rest not
    group = np.zeros(D, dtype=bool)
    group[2:12] = True
    inside = np.abs(C[np.ix_(group, group)][~np.eye(10, dtype=bool)])
    outside = np.abs(C[np.ix_(group, keep & ~group)])
    print(f"     |correlation| inside the group 2..11: {inside.min():.2f} .. {inside.max():.2f}")
    print(f"     |correlation| group vs other columns: max {outside.max():.4f}")

    print("all checks passed" if ok else "SOME CHECKS FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
