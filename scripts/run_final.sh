#!/usr/bin/env bash
# Final measurements: every timed experiment of the report, one after the other, in the same
# session, so that all tables and figures come from the same machine conditions.
#
# Before running (see report/notes.md, "Protocollo per le misure finali"):
#   - laptop on AC power, Windows power mode "Best performance" (Prestazioni elevate),
#   - every other application closed (also the Claude app and VS Code): run from an Ubuntu terminal,
#   - nothing large in /tmp (in WSL it is a RAM disk); the script checks it.
#
# Usage: scripts/run_final.sh [output dir]          (default results/final/<date-time>)
#   PARTS="..." runs only some parts, e.g. PARTS="roofs pipeline"; the parts, in order:
#     checks build tsan roofs pipeline esa nosimd reductions covariance normalize schedules layout
#   FORCE=1 runs even if a check fails (for a test run only).
# Takes about 1-1.5 hours with all parts. Everything printed is also saved in <output dir>/run.log.
set -euo pipefail
cd "$(dirname "$0")/.."

OUT=${1:-results/final/$(date +%Y%m%d-%H%M)}
PARTS=${PARTS:-checks build tsan roofs pipeline esa nosimd reductions covariance normalize schedules layout}
THREADS_ALL="1 2 4 8 16 32"        # the course list: up to 2x the 16 hardware threads
THREADS_NOSIMD="1 2 4 8 16"
ARCHER=/usr/lib/llvm-21/lib/libarcher.so
# matrices (can be overridden, e.g. with small files for a quick test of the script)
D500=${D500:-data/synthetic_n1300k_d500.bin}  # reference matrix for the timings (1.3*10^6 x 500,
                                              # sequential pipeline ~10 s at full CPU speed, D7)
LAYOUT_DATA=${LAYOUT_DATA:-data/synthetic_d500.bin}  # 10^6 x 500 for the layout part: it holds X, the
                                              # column-major copy and (transpose) a third matrix,
                                              # 3 x 5.2 GB would not fit in memory; 3 x 4 GB does
D100=${D100:-data/synthetic.bin}            # second size (10^6 x 100)
ESA=${ESA:-data/esa_mission1.bin}           # real data (14 728 320 x 76, 9 GB)
TSAN_DATA=${TSAN_DATA:-data/synthetic_tsan.bin}  # small matrix for ThreadSanitizer

mkdir -p "$OUT"
exec > >(tee -a "$OUT/run.log") 2>&1

want() { [[ " $PARTS " == *" $1 "* ]]; }
step() { echo; echo "=== $(date +%T)  $*"; }
fail() {
    echo "CHECK FAILED: $*"
    if [ "${FORCE:-0}" != 1 ]; then exit 1; fi
    echo "(FORCE=1: going on anyway)"
}
swap_out() { awk '/^pswpout/ {print $2}' /proc/vmstat; }

# Tell the kernel to forget its cached copy of the data files (page cache): with the 9 GB ESA
# matrix, cached files push the matrix itself into swap (P14, P15). No sudo needed.
drop_data_cache() {
    python3 -I -c '
import glob, os
for f in glob.glob("data/**/*", recursive=True):
    if os.path.isfile(f):
        fd = os.open(f, os.O_RDONLY); os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED); os.close(fd)'
}

# run "$@" once per thread count in $1 (list), with the given OMP_SCHEDULE
sweep() {
    local list=$1 sched=$2; shift 2
    for t in $list; do
        echo "-- threads $t  schedule $sched"
        OMP_NUM_THREADS=$t OMP_SCHEDULE=$sched "$@"
    done
}

echo "output: $OUT   parts: $PARTS"
SWAP0=$(swap_out)

# ------------------------------------------------------------------------------------------
if want checks; then
    step "checks and environment"
    for f in $D500 $LAYOUT_DATA $D100 $ESA $TSAN_DATA; do [ -f "$f" ] || fail "missing $f"; done
    tmp_mb=$(df -m --output=used /tmp | tail -1 | tr -d ' ')
    echo "/tmp uses $tmp_mb MB"
    [ "$tmp_mb" -lt 500 ] || fail "/tmp holds $tmp_mb MB (RAM disk in WSL): delete large files first"
    used_mb=$(free -m | awk '/^Mem:/ {print $3}')
    echo "memory used before starting: $used_mb MB"
    [ "$used_mb" -lt 2000 ] || fail "$used_mb MB already in use: close other programs"
    [ -z "$(git status --porcelain --untracked-files=no)" ] || fail "uncommitted changes: commit first, so the results match a commit"
    drop_data_cache
    {
        echo "date: $(date -Is)"
        echo "commit: $(git rev-parse HEAD)"
        echo "kernel: $(uname -r)"
        grep PRETTY_NAME /etc/os-release
        echo; lscpu
        echo; free -m
        echo; g++ --version | head -1
        clang++ --version | head -1
        cmake --version | head -1
        python3 -c 'import numpy, sklearn, sys; print("python", sys.version.split()[0], "numpy", numpy.__version__, "scikit-learn", sklearn.__version__)'
        echo; echo "Windows power scheme:"; powercfg.exe /getactivescheme 2>/dev/null | tr -d '\r' || echo "(powercfg not reachable)"
        echo "  (Windows 11 \"power mode\" (Settings > System > Power) is not shown here: the measured"
        echo "   frequency, frequency_start.csv, tells whether the CPU ran at full speed)"
        echo "Battery status (2 = on AC power):"
        powershell.exe -NoProfile -Command '(Get-CimInstance Win32_Battery).BatteryStatus' 2>/dev/null | tr -d '\r' || echo "(not reachable)"
        echo "Flags: Release -O3 -march=native -fopenmp; no-SIMD build: -fno-tree-vectorize and DISABLE_SIMD (simd.hpp)"
    } > "$OUT/environment.txt" 2>&1
    cat "$OUT/environment.txt" | grep -E "date|commit|Model name|power|Battery|^[0-9]" || true
fi

# ------------------------------------------------------------------------------------------
if want build; then
    step "build: measurement, no-SIMD, ThreadSanitizer"
    cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DENABLE_SIMD=ON > /dev/null
    cmake --build build -j > /dev/null
    cmake -S . -B build-novec -DCMAKE_BUILD_TYPE=Release -DENABLE_SIMD=OFF > /dev/null
    cmake --build build-novec -j > /dev/null
    CXX=clang++ cmake -S . -B build-tsan -DCMAKE_BUILD_TYPE=Debug -DCMAKE_CXX_FLAGS="-fsanitize=thread -g -O1" > /dev/null
    cmake --build build-tsan -j > /dev/null 2>&1
    echo "builds done"
fi

# ------------------------------------------------------------------------------------------
if want tsan; then
    # course rule: every parallel program runs once under ThreadSanitizer before any timing
    step "ThreadSanitizer + Archer on every parallel program"
    tsan_total=0
    for sched in static dynamic,1; do
        while read -r prog args; do
            n=$(TSAN_OPTIONS=ignore_noninstrumented_modules=1 OMP_TOOL_LIBRARIES=$ARCHER \
                OMP_NUM_THREADS=4 OMP_SCHEDULE=$sched ./build-tsan/$prog $args 2>&1 |
                grep -c "WARNING: ThreadSanitizer" || true)
            echo "  $sched  $prog $args: $n warnings"
            tsan_total=$((tsan_total + n))
        done <<EOF
stats $TSAN_DATA
normalize $TSAN_DATA
covariance $TSAN_DATA par_critical par_reduction par_atomic par_cols
pca $TSAN_DATA --par
pca $TSAN_DATA --par --inplace
reduction_variants $TSAN_DATA
layout $TSAN_DATA /dev/null rows_par bycols_par colmajor_par transpose
bandwidth 200000
peak_flops 1
frequency 10
EOF
    done
    echo "ThreadSanitizer warnings in total: $tsan_total" | tee "$OUT/tsan.txt"
    [ "$tsan_total" -eq 0 ] || fail "data races reported"
fi

# ------------------------------------------------------------------------------------------
if want roofs; then
    step "frequency, memory bandwidth and compute peak (roofline roofs)"
    sweep "1 2 4 6 8 10 12 16" static ./build/frequency 200 "$OUT/frequency_start.csv"
    sweep "1 2 4 6 8 10 12 16" static ./build/bandwidth 50000000 "$OUT/bandwidth.csv"
    sweep "1 2 4 6 8 10 12 16" static ./build/peak_flops 100000000 "$OUT/peak_flops.csv"
fi

# ------------------------------------------------------------------------------------------
if want pipeline; then
    # strong scaling of the whole pipeline: sequential once, parallel for every thread count
    # (the program sets the schedule of each stage itself: static, covariance dynamic,8)
    for m in $D500 $D100; do
        name=$(basename "$m" .bin)
        step "pipeline strong scaling on $name"
        drop_data_cache
        ./build/pca "$m" --seq --csv "$OUT/pipeline_$name.csv"
        sweep "$THREADS_ALL" static ./build/pca "$m" --par --csv "$OUT/pipeline_$name.csv"
    done
fi

if want esa; then
    step "pipeline strong scaling on the ESA data (z-score in place)"
    drop_data_cache
    ./build/pca $ESA --seq --inplace --csv "$OUT/pipeline_esa.csv"
    for t in $THREADS_ALL; do
        drop_data_cache
        echo "-- threads $t"
        OMP_NUM_THREADS=$t ./build/pca $ESA --par --inplace --csv "$OUT/pipeline_esa.csv"
    done
fi

if want nosimd; then
    step "pipeline without SIMD (build-novec) on $(basename $D500 .bin)"
    drop_data_cache
    ./build-novec/pca $D500 --seq --csv "$OUT/pipeline_d500_nosimd.csv"
    sweep "$THREADS_NOSIMD" static ./build-novec/pca $D500 --par --csv "$OUT/pipeline_d500_nosimd.csv"
fi

# ------------------------------------------------------------------------------------------
if want reductions; then
    step "reduction strategies, false sharing and locks (column sums)"
    # every variant on 10^6 x 100; on 10^6 x 500 without the two very slow per-element ones
    sweep "$THREADS_ALL" static ./build/reduction_variants $D100 "$OUT/reductions_d100.csv"
    sweep "$THREADS_ALL" static ./build/reduction_variants $D500 "$OUT/reductions_d500.csv" \
        seq reduction local_critical local_atomic lock_coarse lock_fine shared_interleaved shared_packed shared_padded
fi

if want covariance; then
    step "covariance: critical vs reduction vs atomic vs by columns"
    # same schedule as in the pipeline (dynamic,8, chosen in P4)
    OMP_NUM_THREADS=1 ./build/covariance $D500 --csv "$OUT/covariance_d500.csv" blocked_seq
    sweep "$THREADS_ALL" dynamic,8 ./build/covariance $D500 --csv "$OUT/covariance_d500.csv" par_critical par_reduction par_cols
    OMP_NUM_THREADS=1 ./build/covariance $D100 --csv "$OUT/covariance_d100.csv" blocked_seq
    sweep "$THREADS_ALL" dynamic,8 ./build/covariance $D100 --csv "$OUT/covariance_d100.csv" par_critical par_reduction par_atomic par_cols
fi

if want normalize; then
    step "normalization (z-score, min-max): first write vs steady state"
    sweep "$THREADS_ALL" static ./build/normalize $D500 --csv "$OUT/normalize_d500.csv"
fi

if want schedules; then
    step "schedule and chunk: statistics, normalization, covariance (8 and 16 threads)"
    THREADS="8 16" scripts/run_schedules.sh "$OUT/schedules_stats_d500.csv" \
        ./build/layout $D500 "$OUT/schedules_stats_d500.csv" rows_par colmajor_par
    THREADS="8 16" scripts/run_schedules.sh "$OUT/schedules_normalize_d500.csv" \
        ./build/normalize $D500 --csv "$OUT/schedules_normalize_d500.csv"
    THREADS="8 16" scripts/run_schedules.sh "$OUT/schedules_covariance_d500.csv" \
        ./build/covariance $D500 --csv "$OUT/schedules_covariance_d500.csv" par_reduction
fi

if want layout; then
    step "layout: by rows, by columns, column-major copy"
    OMP_NUM_THREADS=1 ./build/layout $LAYOUT_DATA "$OUT/layout_d500.csv" rows_seq bycols_seq colmajor_seq
    sweep "1 2 4 8 16" static ./build/layout $LAYOUT_DATA "$OUT/layout_d500.csv" rows_par bycols_par colmajor_par transpose
fi

# ------------------------------------------------------------------------------------------
step "end"
if want roofs; then
    sweep "1 16" static ./build/frequency 200 "$OUT/frequency_end.csv"
fi
echo "pages written to swap during the run: $(( $(swap_out) - SWAP0 ))  (should be 0)"
echo "results in $OUT"
