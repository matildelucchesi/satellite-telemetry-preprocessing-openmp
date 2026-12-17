#!/usr/bin/env python3
"""Roofline plot of the pipeline stages, from the measured CSV files.

Roofs (measured, not datasheet):
  - memory: best bandwidth over the five STREAM-like kernels (results/bandwidth.csv);
  - compute: best AVX2 FMA peak (results/peak_flops.csv), plus the scalar peak for 1 thread.
Points: median stage times of the pipeline on the reference matrix, sequential and with
THREADS_PAR threads, plus the covariance without SIMD. File names: the final run of
scripts/run_final.sh (pipeline_synthetic_n1300k_d500.csv, best configuration 16 threads) or,
if that file is missing, the earlier development runs (pipeline_d500.csv, 8 threads).

Arithmetic intensity (AI) = FLOP / bytes moved to or from memory, counted like STREAM
(every array once, no write-allocate):
  statistics  5 FLOP per value (pass 1: 1 add; pass 2: sub, mul, add, add), 2 reads of X
  z-score     2 FLOP per value (sub, mul), read X + write Z
  covariance  N*D*(D+1) FLOP (upper triangle, 1 FMA = 2 FLOP), Z read once (ideal blocking)
  projection  2*D FLOP per row (dot product), read Z
The power iteration is left out: its 2 MB matrix lives in cache and it takes < 0.05 % of the time.

Usage: python3 scripts/plot_roofline.py [results dir] [output prefix]
Writes <prefix>.pdf (for the report), <prefix>.png and <prefix>.csv (the plotted numbers).
"""
import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

RESULTS = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("results")
PREFIX = Path(sys.argv[2]) if len(sys.argv) > 2 else RESULTS / "roofline"
if (RESULTS / "pipeline_synthetic_n1300k_d500.csv").exists():
    PIPELINE, THREADS_PAR = "pipeline_synthetic_n1300k_d500.csv", 16
else:
    PIPELINE, THREADS_PAR = "pipeline_d500.csv", 8

# Reference palette (categorical slots in fixed order), text inks, hairline grid.
STAGE_COLOR = {
    "statistics": "#257de0",
    "zscore": "#f47230",
    "covariance": "#00b894",
    "projection": "#6a4ce2",
}
STAGE_LABEL = {
    "statistics": "statistics",
    "zscore": "z-score",
    "covariance": "covariance",
    "projection": "projection",
}
STAGE_MARKER = {"statistics": "o", "zscore": "s", "covariance": "D", "projection": "^"}
# label position next to each point, in points: (dx, dy, horizontal alignment)
LABEL_OFFSET = {
    ("statistics", "SIMD"): (9, 2, "left"),
    ("projection", "SIMD"): (-9, 4, "right"),
    ("zscore", "SIMD"): (-9, 0, "right"),
    ("covariance", "SIMD"): (0, 11, "center"),
    ("covariance", "no SIMD"): (0, -12, "center"),
}
TEXT = "#1f1f1f"
TEXT_2 = "#6b6b6b"
GRID = "#e7e7e7"


def read_csv(name):
    with open(RESULTS / name, newline="") as f:
        return list(csv.DictReader(f))


def stage_time(rows, pipeline, threads, stage):
    for r in rows:
        if r["pipeline"] == pipeline and int(r["threads"]) == threads and r["stage"] == stage:
            return float(r["median"]), int(r["N"]), int(r["D"])
    raise KeyError(f"{pipeline} {threads} {stage}")


def flops_bytes(stage, n, d):
    nd = n * d
    if stage == "statistics":
        return 5 * nd, 2 * 8 * nd
    if stage == "zscore":
        return 2 * nd, 2 * 8 * nd
    if stage == "covariance":
        return n * d * (d + 1), 8 * nd
    if stage == "projection":
        return 2 * nd, 8 * nd + 8 * n
    raise KeyError(stage)


def best(rows, kernel, threads, col):
    """Best value of a column for one kernel (or any kernel, if kernel is None) at a thread count."""
    return max(float(r[col]) for r in rows
               if (kernel is None or r["kernel"] == kernel) and int(r["threads"]) == threads)


pipeline = read_csv(PIPELINE)
nosimd = read_csv("pipeline_d500_nosimd.csv")
bw = read_csv("bandwidth.csv")
peak = read_csv("peak_flops.csv")

roofs = {
    1: {"bw": best(bw, None, 1, "GBps_best"), "peak": best(peak, "avx2", 1, "GFLOPs_best"),
        "scalar": best(peak, "scalar", 1, "GFLOPs_best")},
    THREADS_PAR: {"bw": best(bw, None, THREADS_PAR, "GBps_best"),
                  "peak": best(peak, "avx2", THREADS_PAR, "GFLOPs_best")},
}

points = []   # (panel threads, stage, variant, AI, GFLOP/s, seconds)
for threads, (pipe, thr) in {1: ("seq", 1), THREADS_PAR: ("par", THREADS_PAR)}.items():
    for stage in STAGE_COLOR:
        t, n, d = stage_time(pipeline, pipe, thr, stage)
        fl, by = flops_bytes(stage, n, d)
        points.append((threads, stage, "SIMD", fl / by, fl / t / 1e9, t))
t, n, d = stage_time(nosimd, "seq", 1, "covariance")
fl, by = flops_bytes("covariance", n, d)
points.append((1, "covariance", "no SIMD", fl / by, fl / t / 1e9, t))

with open(PREFIX.with_suffix(".csv"), "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["threads", "stage", "variant", "AI_flop_per_byte", "GFLOPs", "seconds",
                "roof_GFLOPs", "fraction_of_roof"])
    for thr, stage, var, ai, g, t in points:
        r = roofs[thr]
        top = r["scalar"] if var == "no SIMD" else r["peak"]
        roof = min(top, ai * r["bw"])
        w.writerow([thr, stage, var, f"{ai:.4g}", f"{g:.4g}", f"{t:.4g}", f"{roof:.4g}", f"{g / roof:.3f}"])

plt.rcParams.update({"font.size": 9, "axes.edgecolor": TEXT_2, "axes.labelcolor": TEXT,
                     "xtick.color": TEXT_2, "ytick.color": TEXT_2, "text.color": TEXT})
fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.4), sharey=True)
ai_min, ai_max = 0.05, 300
for ax, thr in zip(axes, (1, THREADS_PAR)):
    r = roofs[thr]
    ridge = r["peak"] / r["bw"]
    ax.plot([ai_min, ridge, ai_max], [ai_min * r["bw"], r["peak"], r["peak"]], color=TEXT, lw=2)
    ax.text(0.8, 0.8 * r["bw"] / 5, f"memory {r['bw']:.0f} GB/s", ha="left", va="top",
            color=TEXT_2, fontsize=8)
    ax.text(ai_max / 1.15, r["peak"] * 1.12, f"AVX2 peak {r['peak']:.0f} GFLOP/s",
            ha="right", color=TEXT_2, fontsize=8)
    if "scalar" in r:
        s_ridge = r["scalar"] / r["bw"]
        ax.plot([s_ridge, ai_max], [r["scalar"], r["scalar"]], color=TEXT_2, lw=1.2, ls="--")
        ax.text(ai_max / 1.15, r["scalar"] * 1.12, f"scalar peak {r['scalar']:.0f} GFLOP/s",
                ha="right", color=TEXT_2, fontsize=8)
    for p_thr, stage, var, ai, g, _ in points:
        if p_thr != thr:
            continue
        filled = var == "SIMD"
        ax.plot(ai, g, marker=STAGE_MARKER[stage], ms=8, ls="none",
                mfc=STAGE_COLOR[stage] if filled else "white", mec=STAGE_COLOR[stage], mew=1.8,
                zorder=3)
        label = STAGE_LABEL[stage] + ("" if filled else " (no SIMD)")
        dx, dy, ha = LABEL_OFFSET[(stage, var)]
        ax.annotate(label, (ai, g), xytext=(dx, dy), textcoords="offset points", ha=ha,
                    va="center", fontsize=8, color=TEXT)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(ai_min, ai_max)
    ax.set_ylim(0.5, 1000)
    ax.grid(True, which="major", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.set_title("1 thread (sequential)" if thr == 1 else f"{thr} threads", fontsize=9, color=TEXT)
    ax.set_xlabel("arithmetic intensity (FLOP/byte)")
axes[0].set_ylabel("performance (GFLOP/s)")
fig.tight_layout()
fig.savefig(PREFIX.with_suffix(".pdf"))
fig.savefig(PREFIX.with_suffix(".png"), dpi=200)
print(f"wrote {PREFIX}.pdf/.png/.csv")
print(open(PREFIX.with_suffix(".csv")).read())
