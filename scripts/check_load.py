"""Print the same elements as the C++ check_load program, to compare the two readers.

Usage: python3 scripts/check_load.py data/synthetic.bin
"""

import sys

from matrix_io import read_matrix


def main():
    if len(sys.argv) != 2:
        sys.exit(f"usage: {sys.argv[0]} <matrix file>")
    X = read_matrix(sys.argv[1])
    N, D = X.shape
    print(f"N={N} D={D}")
    last_row, last_col = N - 1, D - 1
    picks = [(0, 0), (0, 1), (0, 2), (0, last_col), (last_row // 2, 5), (last_row, 1), (last_row, last_col)]
    for i, j in picks:
        print(f"X[{i}][{j}] = {X[i, j]:.17g}")


if __name__ == "__main__":
    main()
