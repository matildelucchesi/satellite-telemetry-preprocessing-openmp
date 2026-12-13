#!/usr/bin/env bash
# Vectorization report of gcc for the pipeline sources: which loops were vectorized, and why the
# others were not. Same flags as the measurement build (-O3 -march=native -fopenmp).
#
# Usage: scripts/vectorization_report.sh [output file]   (default results/vectorization_report.txt)
set -euo pipefail

out=${1:-results/vectorization_report.txt}
flags="-std=c++20 -O3 -march=native -fopenmp -Isrc"
{
    echo "# gcc $(g++ -dumpfullversion), flags: $flags"
    for f in src/stats.cpp src/normalize.cpp src/covariance.cpp src/pca.cpp src/column_sums.cpp; do
        echo
        echo "## $f — vectorized loops"
        g++ $flags -c "$f" -o /dev/null -fopt-info-vec-optimized 2>&1 | grep "^$f" | sort -t: -k2,2n -u || true
        echo
        echo "## $f — loops not vectorized (reason)"
        g++ $flags -c "$f" -o /dev/null -fopt-info-vec-missed 2>&1 | grep "^$f" \
            | grep -E "not vectorized:|couldn't vectorize" | sort -t: -k2,2n -u || true
    done
} > "$out"
echo "report written to $out"
