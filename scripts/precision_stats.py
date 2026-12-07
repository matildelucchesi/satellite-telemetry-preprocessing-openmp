"""Precision of the stage-1 variants (two-pass vs Welford, float vs double).

Reference: mean and std of the double data computed with two passes in extended precision
(numpy.longdouble, 80-bit on x86-64 Linux, ~19 significant digits).

Usage: python3 scripts/precision_stats.py <matrix file> <dir written by build/stats_precision>
"""

import sys
from pathlib import Path

import numpy as np

from matrix_io import read_matrix

VARIANTS = [
    "two_pass_double",
    "two_pass_corr_double",
    "welford_double",
    "two_pass_float",
    "two_pass_corr_float",
    "welford_float",
    "two_pass_float_dacc",
    "two_pass_corr_float_dacc",
    "welford_float_dacc",
]
CONSTANT_COL, HUGE_COL = 0, 1
BLOCK = 8   # columns converted to longdouble at a time, to limit memory use


def exact_stats(X):
    """Two-pass mean and population std per column, in extended precision."""
    N, D = X.shape
    mean = np.empty(D, dtype=np.longdouble)
    std = np.empty(D, dtype=np.longdouble)
    for j0 in range(0, D, BLOCK):
        cols = X[:, j0:j0 + BLOCK].astype(np.longdouble)
        m = cols.sum(axis=0) / N
        mean[j0:j0 + BLOCK] = m
        std[j0:j0 + BLOCK] = np.sqrt(((cols - m) ** 2).sum(axis=0) / N)
    return mean, std


def rel_err(got, ref):
    """Relative error; absolute error where the reference is 0 (constant column)."""
    got = np.asarray(got, dtype=np.longdouble)
    scale = np.where(ref != 0, np.abs(ref), 1)
    return np.abs(got - ref) / scale


def main():
    if len(sys.argv) != 3:
        sys.exit(f"usage: {sys.argv[0]} <matrix file> <results dir>")
    X = read_matrix(sys.argv[1])
    results_dir = Path(sys.argv[2])
    D = X.shape[1]
    others = [j for j in range(D) if j not in (CONSTANT_COL, HUGE_COL)]

    ref_mean, ref_std = exact_stats(X)
    # what is left of column 1 after rounding the data to float, computed exactly
    f_mean, f_std = exact_stats(X[:, [HUGE_COL]].astype(np.float32).astype(np.float64))

    print(f"reference (longdouble): column {HUGE_COL} mean {float(ref_mean[HUGE_COL]):.10f}, "
          f"std {float(ref_std[HUGE_COL]):.10f}")
    print(f"column {HUGE_COL} rounded to float, exact stats: mean {float(f_mean[0]):.4f}, "
          f"std {float(f_std[0]):.6f}\n")

    header = (f"{'variant':25s} {'col1 mean':>10s} {'col1 std':>10s} {'col1 std':>12s} "
              f"{'col0 std':>9s} {'others mean':>12s} {'others std':>11s}")
    print(header)
    print(f"{'':25s} {'rel err':>10s} {'rel err':>10s} {'value':>12s} {'abs err':>9s} "
          f"{'max rel err':>12s} {'max rel err':>11s}")
    for name in VARIANTS:
        mean, std, _, _ = read_matrix(results_dir / f"{name}.bin")
        e_mean = rel_err(mean, ref_mean)
        e_std = rel_err(std, ref_std)
        print(f"{name:25s} {float(e_mean[HUGE_COL]):10.1e} {float(e_std[HUGE_COL]):10.1e} "
              f"{std[HUGE_COL]:12.6f} {float(e_std[CONSTANT_COL]):9.1e} "
              f"{float(e_mean[others].max()):12.1e} {float(e_std[others].max()):11.1e}")


if __name__ == "__main__":
    main()
