"""Read and write the binary matrix format shared by the Python scripts and the C++ program.

File layout:
    bytes 0..7    N (number of rows),    int64
    bytes 8..15   D (number of columns), int64
    bytes 16..    N*D float64 values, row by row (row-major)
"""

from pathlib import Path

import numpy as np

HEADER_BYTES = 16   # two int64 values: N and D


def write_matrix(path, X):
    """Write the N x D matrix X to path (header + values)."""
    X = np.ascontiguousarray(X, dtype=np.float64)   # row-major doubles, as the format requires
    N, D = X.shape
    with open(path, "wb") as f:
        np.array([N, D], dtype=np.int64).tofile(f)
        X.tofile(f)


def read_matrix(path):
    """Read a matrix written by write_matrix and return it as an N x D array."""
    N, D = (int(v) for v in np.fromfile(path, dtype=np.int64, count=2))

    # check the size before reading: a truncated or corrupted file is caught here
    expected = HEADER_BYTES + 8 * N * D
    actual = Path(path).stat().st_size
    if actual != expected:
        raise ValueError(f"{path}: size is {actual} bytes, expected {expected} for N={N}, D={D}")

    values = np.fromfile(path, dtype=np.float64, offset=HEADER_BYTES)
    return values.reshape(N, D)
