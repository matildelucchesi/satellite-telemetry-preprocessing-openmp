"""Generate a synthetic N x D telemetry-like matrix and save it in the binary format of matrix_io.py.

Recipe (columns):
    0        constant sensor (std = 0)                    -> division by zero in normalization
    1        huge center (1e8), amplitude 1               -> numerical precision of the variance
    2..11    group driven by a hidden orbital signal      -> covariance / first principal component
    others   independent sensors with very different scales -> statistics / normalization

Usage examples:
    python3 scripts/generate_synthetic.py                         # 1,000,000 x 100 -> data/synthetic.bin
    python3 scripts/generate_synthetic.py --rows 5 --cols 16 --show
"""

import argparse
import time
from pathlib import Path

import numpy as np

from matrix_io import read_matrix, write_matrix

CONSTANT_COL = 0
HUGE_COL = 1
GROUP_FIRST, GROUP_LAST = 2, 12      # correlated group: columns 2..11 (last excluded)
MIN_COLS = GROUP_LAST                # need at least 12 columns for the special ones

PERIOD = 180                         # rows per orbit: 90 min / 30 s


def generate(N, D, seed):
    """Return the synthetic N x D matrix (float64, row-major)."""
    rng = np.random.default_rng(seed)

    # ingredient 1: every sensor has its own center and amplitude, on very different scales
    centers = rng.uniform(-1000, 1000, size=D)
    amplitudes = 10 ** rng.uniform(-2, 2, size=D)     # from 0.01 to 100
    X = rng.normal(loc=centers, scale=amplitudes, size=(N, D))

    # ingredient 2: constant sensor
    X[:, CONSTANT_COL] = 7.0

    # ingredient 3: huge center, small oscillations
    X[:, HUGE_COL] = rng.normal(loc=1e8, scale=1.0, size=N)

    # ingredient 4: hidden orbital signal added to a group of sensors
    t = np.arange(N)                                   # row index = time
    signal = np.sin(2 * np.pi * t / PERIOD)
    n_group = GROUP_LAST - GROUP_FIRST
    ratios = rng.uniform(2, 5, size=n_group)           # signal 2-5x the sensor's own noise
    signs = rng.choice([-1.0, 1.0], size=n_group)      # some sensors go down when others go up
    weights = signs * ratios * amplitudes[GROUP_FIRST:GROUP_LAST]
    X[:, GROUP_FIRST:GROUP_LAST] += np.outer(signal, weights)

    return X


def main():
    default_out = Path(__file__).resolve().parent.parent / "data" / "synthetic.bin"

    parser = argparse.ArgumentParser(description="Generate the synthetic telemetry matrix.")
    parser.add_argument("--rows", type=int, default=1_000_000, help="N, number of rows (time instants)")
    parser.add_argument("--cols", type=int, default=100, help=f"D, number of columns (sensors), at least {MIN_COLS}")
    parser.add_argument("--seed", type=int, default=42, help="seed of the random generator")
    parser.add_argument("--out", type=Path, default=default_out, help="output file")
    parser.add_argument("--show", action="store_true", help="print the matrix (only for small sizes)")
    args = parser.parse_args()

    if args.rows < 1:
        parser.error("--rows must be at least 1")
    if args.cols < MIN_COLS:
        parser.error(f"--cols must be at least {MIN_COLS} (special columns 0..{MIN_COLS - 1})")

    start = time.perf_counter()
    X = generate(args.rows, args.cols, args.seed)
    if args.show:
        print(X)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    write_matrix(args.out, X)

    # check: read the file back, it must be bit-for-bit identical to X
    if not np.array_equal(X, read_matrix(args.out)):
        raise RuntimeError("the file read back differs from the generated matrix")

    size_mb = args.out.stat().st_size / 1e6
    elapsed = time.perf_counter() - start
    print(f"saved {args.out}: {args.rows} x {args.cols}, {size_mb:.1f} MB, seed {args.seed} "
          f"(check ok, {elapsed:.1f} s)")


if __name__ == "__main__":
    main()
