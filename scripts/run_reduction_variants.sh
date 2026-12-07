#!/usr/bin/env bash
# Reduction strategies experiment: every column-sum variant with 1, 2, 4, 8, 16 threads.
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
"$(dirname "$0")/run_threads.sh" "$csv" ./build/reduction_variants "$matrix" "$csv" "$@"
