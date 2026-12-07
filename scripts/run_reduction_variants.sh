#!/usr/bin/env bash
# Reduction strategies experiment: run every column-sum variant with 1, 2, 4, 8, 16 threads
# (static schedule) and collect the timings in one CSV file.
#
# Usage: scripts/run_reduction_variants.sh <matrix file> <csv file> [variant ...]
set -euo pipefail

if [ $# -lt 2 ]; then
    echo "usage: $0 <matrix file> <csv file> [variant ...]" >&2
    exit 2
fi
matrix=$1
csv=$2
shift 2

rm -f "$csv"
for t in 1 2 4 8 16; do
    echo "== threads $t"
    OMP_SCHEDULE=static OMP_NUM_THREADS=$t ./build/reduction_variants "$matrix" "$csv" "$@"
done
echo "results in $csv"
