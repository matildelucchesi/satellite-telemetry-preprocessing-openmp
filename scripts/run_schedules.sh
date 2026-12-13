#!/usr/bin/env bash
# Schedule / chunk sweep: run a command once for every OMP_SCHEDULE value below, with the
# thread counts in THREADS (default "8 16"). The command must read the schedule with
# schedule(runtime) and append its results (with the schedule) to the CSV file.
# The CSV file is deleted first.
#
# Usage: scripts/run_schedules.sh <csv file> <command> [arguments...]
# Example: scripts/run_schedules.sh results/schedules_normalize_d500.csv \
#              ./build/normalize data/synthetic_d500.bin --csv results/schedules_normalize_d500.csv
set -euo pipefail

if [ $# -lt 2 ]; then
    echo "usage: $0 <csv file> <command> [arguments...]" >&2
    exit 2
fi
csv=$1
shift

schedules="static static,1 static,64 static,4096 dynamic,1 dynamic,64 dynamic,4096 guided guided,64"
rm -f "$csv"
for t in ${THREADS:-8 16}; do
    for s in $schedules; do
        echo "== threads $t schedule $s"
        OMP_SCHEDULE=$s OMP_NUM_THREADS=$t "$@"
    done
done
echo "results in $csv"
