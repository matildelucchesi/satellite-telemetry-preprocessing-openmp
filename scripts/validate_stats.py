"""Validate the C++ per-column statistics against NumPy and scikit-learn.

Usage: python3 scripts/validate_stats.py <matrix file> <results file written by build/stats>
The results file is a 4 x D matrix: rows are mean, std, min, max.
"""

import sys

import numpy as np
from sklearn.preprocessing import StandardScaler

from matrix_io import read_matrix

RTOL = 1e-10   # relative tolerance: summation order differs between C++ and NumPy


def max_rel_error(got, ref):
    """Largest relative error; where the reference is 0, use the absolute error."""
    scale = np.where(ref != 0, np.abs(ref), 1.0)
    return float(np.max(np.abs(got - ref) / scale))


def main():
    if len(sys.argv) != 3:
        sys.exit(f"usage: {sys.argv[0]} <matrix file> <results file>")
    X = read_matrix(sys.argv[1])
    R = read_matrix(sys.argv[2])
    if R.shape != (4, X.shape[1]):
        sys.exit(f"results have shape {R.shape}, expected (4, {X.shape[1]})")
    mean, std, mn, mx = R

    scaler = StandardScaler().fit(X)
    checks = [
        ("mean vs numpy.mean", mean, X.mean(axis=0)),
        ("std  vs numpy.std", std, X.std(axis=0)),
        ("mean vs StandardScaler.mean_", mean, scaler.mean_),
        ("std  vs sqrt(StandardScaler.var_)", std, np.sqrt(scaler.var_)),
        ("min  vs numpy.min", mn, X.min(axis=0)),
        ("max  vs numpy.max", mx, X.max(axis=0)),
    ]

    ok = True
    for name, got, ref in checks:
        err = max_rel_error(got, ref)
        passed = err <= RTOL
        ok &= passed
        print(f"{'OK  ' if passed else 'FAIL'} {name:36s} max relative error {err:.2e}")
    print("all checks passed" if ok else "SOME CHECKS FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
