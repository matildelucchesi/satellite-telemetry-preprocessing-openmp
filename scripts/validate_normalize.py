"""Validate the C++ normalizations against scikit-learn (StandardScaler, MinMaxScaler).

Usage: python3 scripts/validate_normalize.py <matrix file> <output prefix used with build/normalize>
Reads <prefix>_zscore.bin and <prefix>_minmax.bin.

Tolerance. A normalized value is (x - offset) * scale. A tiny relative error e in the offset
(mean or min, e ~ 1e-15 from rounding in the sums) becomes an absolute error of about
e * |offset| / spread in the result: it is amplified by |offset| / spread (|mean| / std for the
z-score, max(|min|, |max|) / range for min-max). For column 1 (mean 1e8, std 1) the factor is
1e8, so differences of ~1e-8..1e-6 are expected there and are not bugs. The tolerance of each
column is therefore  ABS_TOL + REL_TOL * amplification.

The reference is not exact either: on a row-major matrix, numpy's mean(axis=0) (used by
StandardScaler) adds the rows one after the other, with relative error ~1e-14 on N = 1e6
(measured 8.5e-15 on column 1, while the corrected two-pass C++ mean has 4e-17). REL_TOL
leaves room for the error of the reference, not only of the C++ result.
"""

import sys

import numpy as np
from sklearn.preprocessing import MinMaxScaler, StandardScaler

from matrix_io import read_matrix

ABS_TOL = 1e-12
REL_TOL = 1e-12


def report(name, ok, detail=""):
    print(f"{'OK  ' if ok else 'FAIL'} {name:46s} {detail}")
    return ok


def check_against(name, got, ref, tol):
    """Per-column max difference compared with the per-column tolerance."""
    diff = np.abs(got - ref).max(axis=0)
    worst = int(np.argmax(diff / tol))
    ok = bool((diff <= tol).all())
    return report(f"{name} vs scikit-learn", ok,
                  f"max diff {diff.max():.1e} (col {int(diff.argmax())}); "
                  f"worst diff/tolerance {diff[worst] / tol[worst]:.1e} (col {worst})")


def main():
    if len(sys.argv) != 3:
        sys.exit(f"usage: {sys.argv[0]} <matrix file> <output prefix>")
    X = read_matrix(sys.argv[1])
    Z = read_matrix(sys.argv[2] + "_zscore.bin")
    M = read_matrix(sys.argv[2] + "_minmax.bin")
    if Z.shape != X.shape or M.shape != X.shape:
        sys.exit("output shapes differ from the input")

    mean, std = X.mean(axis=0), X.std(axis=0)
    lo, hi = X.min(axis=0), X.max(axis=0)
    const = std == 0
    safe_std = np.where(const, 1.0, std)
    safe_range = np.where(hi > lo, hi - lo, 1.0)
    tol_z = ABS_TOL + REL_TOL * np.abs(mean) / safe_std
    tol_m = ABS_TOL + REL_TOL * np.maximum(np.abs(lo), np.abs(hi)) / safe_range

    ok = True
    ok &= check_against("z-score", Z, StandardScaler().fit_transform(X), tol_z)
    ok &= check_against("min-max", M, MinMaxScaler().fit_transform(X), tol_m)
    ok &= report("no NaN or infinity in the outputs", bool(np.isfinite(Z).all() and np.isfinite(M).all()))

    # properties of the results
    zm, zs = np.abs(Z.mean(axis=0)), np.abs(Z.std(axis=0) - 1)
    ok &= report("z-score: mean 0 on every column", bool((zm <= tol_z).all()),
                 f"max |mean| {zm.max():.1e} (col {int(zm.argmax())})")
    ok &= report("z-score: std 1 on non-constant columns", bool((zs[~const] <= 1e-9).all()),
                 f"max |std - 1| {zs[~const].max():.1e}")
    ok &= report("min-max: min 0 and max 1 on non-constant columns",
                 bool(np.allclose(M[:, ~const].min(axis=0), 0, atol=1e-12) and
                      np.allclose(M[:, ~const].max(axis=0), 1, atol=1e-12)))
    ok &= report(f"constant columns {np.flatnonzero(const).tolist()}: output exactly 0",
                 bool((Z[:, const] == 0).all() and (M[:, const] == 0).all()))

    print("all checks passed" if ok else "SOME CHECKS FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
