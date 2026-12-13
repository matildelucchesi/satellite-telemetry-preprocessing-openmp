#!/usr/bin/env bash
# Strong-scaling sweep: run a command with 1, 2, 4, 8, 16, 32 threads (the course list, up to
# 2x the 16 hardware threads: 32 is oversubscription, more threads than the CPU can run at once).
# Another list can be given in THREADS, e.g. THREADS="1 2 4 8 10 12 16 20 32".
# The schedule is OMP_SCHEDULE if set, otherwise static (never the libgomp default dynamic,1).
# The CSV file is deleted first, so the command (which appends to it) starts from empty.
#
# Usage: scripts/run_threads.sh <csv file> <command> [arguments...]
# Example: scripts/run_threads.sh results/normalize_d500.csv \
#              ./build/normalize data/synthetic_d500.bin --csv results/normalize_d500.csv
set -euo pipefail

if [ $# -lt 2 ]; then
    echo "usage: $0 <csv file> <command> [arguments...]" >&2
    exit 2
fi
csv=$1
shift

rm -f "$csv"
for t in ${THREADS:-1 2 4 8 16 32}; do
    echo "== threads $t"
    OMP_SCHEDULE=${OMP_SCHEDULE:-static} OMP_NUM_THREADS=$t "$@"
done
echo "results in $csv"
