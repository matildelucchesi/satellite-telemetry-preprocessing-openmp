#!/usr/bin/env python3
"""Column statistics and eigenvalues of the correlation matrix of a large matrix file, read in
blocks of rows (the full ESA matrix is 9 GB: NumPy cannot hold it together with its copies).

Prints the smallest standard deviations, the columns scikit-learn would treat as constant
(StandardScaler's rule: var <= N*eps*var + (N*mean*eps)^2), and the first eigenvalues with
lambda2 / lambda1, which sets the convergence speed of the power iteration.

Usage: python3 scripts/esa_spectrum.py <matrix file>
"""
import sys

import numpy as np

from matrix_io import HEADER_BYTES

BLOCK = 1 << 20   # rows per block


def main():
    if len(sys.argv) != 2:
        sys.exit(f"usage: {sys.argv[0]} <matrix file>")
    N, D = (int(v) for v in np.fromfile(sys.argv[1], dtype=np.int64, count=2))
    X = np.memmap(sys.argv[1], dtype=np.float64, mode="r", offset=HEADER_BYTES, shape=(N, D))

    # pass 1: mean; pass 2: centered cross-products, with the same correction as the C++ code
    total = np.zeros(D)
    for r in range(0, N, BLOCK):
        total += X[r:r + BLOCK].sum(axis=0)
    mean = total / N
    S = np.zeros((D, D))
    c = np.zeros(D)
    for r in range(0, N, BLOCK):
        Y = X[r:r + BLOCK] - mean
        S += Y.T @ Y
        c += Y.sum(axis=0)
    S -= np.outer(c, c) / N
    var = np.diag(S) / N
    std = np.sqrt(np.maximum(var, 0.0))

    eps = np.finfo(np.float64).eps
    constant = var <= N * eps * var + (N * mean * eps) ** 2
    print(f"N = {N}, D = {D}")
    print("smallest standard deviations:")
    for j in np.argsort(std)[:10]:
        print(f"  column {j:3d}  std {std[j]:.3e}  mean {mean[j]:.4f}")
    print("constant columns (scikit-learn rule):", np.flatnonzero(constant).tolist())

    inv = np.where(constant, 0.0, 1.0 / np.where(std > 0, std, 1.0))
    C = S / N * np.outer(inv, inv)   # correlation matrix = covariance of the z-scores
    w = np.linalg.eigvalsh(C)[::-1]
    print("largest eigenvalues:", np.array2string(w[:5], precision=4))
    print(f"lambda2 / lambda1 = {w[1] / w[0]:.4f}  -> about "
          f"{np.log(1e-12) / np.log(w[1] / w[0]):.0f} iterations to reach 1e-12; trace {np.trace(C):.3f}")


if __name__ == "__main__":
    main()
