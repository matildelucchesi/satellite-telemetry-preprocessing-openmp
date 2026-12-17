#!/usr/bin/env python3
"""Figures of the report, from the CSV files written by scripts/run_final.sh.

Every figure is a PDF (for the LaTeX report) and a PNG (for slides and quick viewing).
Plotted values are medians of 5 runs after warm-up; where shown, error bars span min-max.

  speedup_stages       speedup of each stage and of the whole pipeline (reference matrix)
  speedup_datasets     speedup of the whole pipeline on the three data sets
  time_breakdown       time per stage vs threads, absolute and as share of the total (Amdahl)
  simd                 slowdown of each stage without vectorization (build-novec)
  reductions           column sums: private sums vs false sharing vs atomic/lock per element
  covariance_variants  covariance: private matrix + critical / reduction / by columns / atomic
  first_touch          z-score into a freshly allocated vs an already used output
  schedules            schedule and chunk for statistics, z-score and covariance
  layout               statistics by rows, by columns, on a column-major copy

The roofline is drawn by scripts/plot_roofline.py.

Usage: python3 scripts/plot_results.py [results dir] [output dir]
Default: the latest run in results/final, figures in <results dir>/figures.
"""
import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter  # noqa: E402

if len(sys.argv) > 1:
    RESULTS = Path(sys.argv[1])
else:
    RESULTS = sorted(p for p in Path("results/final").iterdir() if p.is_dir())[-1]
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else RESULTS / "figures"
OUT.mkdir(parents=True, exist_ok=True)

# Reference palette: categorical slots always in this order; text inks; hairline grid.
C1, C2, C3, C4 = "#257de0", "#f47230", "#00b894", "#6a4ce2"
TEXT = "#1f1f1f"
TEXT_2 = "#6b6b6b"
GRID = "#e7e7e7"
NEUTRAL = "#b8b8b8"

STAGES = ["statistics", "zscore", "covariance", "projection"]
STAGE_LABEL = {"statistics": "statistics", "zscore": "z-score", "covariance": "covariance",
               "projection": "projection", "power": "power iteration", "total": "whole pipeline"}
STAGE_COLOR = {"statistics": C1, "zscore": C2, "covariance": C3, "projection": C4}
STAGE_MARKER = {"statistics": "o", "zscore": "s", "covariance": "D", "projection": "^"}
HW_THREADS = 16

plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 9, "axes.edgecolor": TEXT_2, "axes.labelcolor": TEXT,
    "xtick.color": TEXT_2, "ytick.color": TEXT_2, "text.color": TEXT, "legend.frameon": False,
    "legend.fontsize": 8, "lines.linewidth": 2, "lines.markersize": 5,
})


def read(name):
    with open(RESULTS / name, newline="") as f:
        return list(csv.DictReader(f))


def style(ax, grid_y=True):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    if grid_y:
        ax.grid(True, axis="y", which="major", color=GRID, lw=0.6)
    ax.set_axisbelow(True)


def log_y(ax):
    """Log scale with ticks at 1, 2, 5 x 10^k written as plain numbers."""
    ax.set_yscale("log")
    ax.yaxis.set_major_locator(LogLocator(base=10, subs=(1, 2, 5)))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.yaxis.set_minor_formatter(NullFormatter())


def thread_axis(ax, threads):
    ax.set_xscale("log", base=2)
    ax.set_xticks(threads)
    ax.set_xticklabels([str(t) for t in threads])
    ax.minorticks_off()
    ax.set_xlabel("threads")
    ax.axvline(HW_THREADS, color=TEXT_2, lw=0.8, ls=":")


def save(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / f"{name}.pdf")
    fig.savefig(OUT / f"{name}.png", dpi=200)
    plt.close(fig)
    print(f"wrote {OUT / name}.pdf/.png")


def pipeline_times(rows):
    """{threads: {stage: median}}; threads 0 = sequential pipeline."""
    out = {}
    for r in rows:
        t = 0 if r["pipeline"].startswith("seq") else int(r["threads"])
        out.setdefault(t, {})[r["stage"]] = float(r["median"])
    return out


def dims(rows):
    return int(rows[0]["N"]), int(rows[0]["D"])


def size_label(n, d):
    return f"{n / 1e6:.3g}·10⁶ × {d}" if n % 10**6 else f"10⁶ × {d}" if n == 10**6 else f"{n} × {d}"


# ---------------------------------------------------------------- pipeline
ref_rows = read("pipeline_synthetic_n1300k_d500.csv")
ref = pipeline_times(ref_rows)
ref_n, ref_d = dims(ref_rows)
par_threads = sorted(t for t in ref if t > 0)


def speedup_stages():
    fig, ax = plt.subplots(figsize=(4.6, 3.4))
    ax.plot(par_threads, par_threads, color=TEXT_2, lw=1, ls="--", label="ideal")
    for s in STAGES:
        ax.plot(par_threads, [ref[0][s] / ref[t][s] for t in par_threads], color=STAGE_COLOR[s],
                marker=STAGE_MARKER[s], label=STAGE_LABEL[s])
    ax.plot(par_threads, [ref[0]["total"] / ref[t]["total"] for t in par_threads], color=TEXT,
            lw=2.5, marker="o", label=STAGE_LABEL["total"])
    thread_axis(ax, par_threads)
    ax.set_ylim(0, 8.5)
    ax.set_ylabel("speedup vs sequential")
    ax.set_title(f"Strong scaling per stage, {size_label(ref_n, ref_d)}")
    ax.text(HW_THREADS * 1.04, 8.2, "16 hardware\nthreads", color=TEXT_2, fontsize=7, va="top")
    ax.legend(loc="upper left")
    style(ax)
    save(fig, "speedup_stages")


def speedup_datasets():
    sets = [("pipeline_synthetic_n1300k_d500.csv", C1), ("pipeline_synthetic.csv", C2),
            ("pipeline_esa.csv", C3)]
    fig, ax = plt.subplots(figsize=(4.6, 3.4))
    ax.plot(par_threads, par_threads, color=TEXT_2, lw=1, ls="--", label="ideal")
    for name, color in sets:
        rows = read(name)
        p = pipeline_times(rows)
        n, d = dims(rows)
        label = ("ESA Mission1, " if "esa" in name else "synthetic, ") + size_label(n, d)
        th = sorted(t for t in p if t > 0)
        sp = [p[0]["total"] / p[t]["total"] for t in th]
        ax.plot(th, sp, color=color, marker="o", label=label)
    thread_axis(ax, par_threads)
    ax.set_ylim(0, 8.5)
    ax.set_ylabel("speedup of the whole pipeline")
    ax.set_title("Strong scaling on the three data sets")
    ax.legend(loc="upper left")
    style(ax)
    save(fig, "speedup_datasets")


def time_breakdown():
    cols = [0] + par_threads
    labels = ["seq"] + [str(t) for t in par_threads]
    # medians of the single stages do not add up exactly to the median of the total (they can
    # come from different runs): bars and shares use the sum of the stage medians
    stage_sum = {c: sum(ref[c][s] for s in STAGES + ["power"]) for c in cols}
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.2, 3.2))
    x = range(len(cols))
    for ax, share in ((a1, False), (a2, True)):
        bottom = [0.0] * len(cols)
        for s in STAGES + ["power"]:
            vals = [ref[c][s] for c in cols]
            if share:
                vals = [100 * v / stage_sum[c] for v, c in zip(vals, cols)]
            color = STAGE_COLOR.get(s, NEUTRAL)
            ax.bar(x, vals, bottom=bottom, width=0.7, color=color, edgecolor="white", lw=1,
                   label=STAGE_LABEL[s])
            bottom = [b + v for b, v in zip(bottom, vals)]
        ax.set_xticks(list(x))
        ax.set_xticklabels(labels)
        ax.set_xlabel("threads")
        style(ax)
    for i, c in enumerate(cols):
        a1.text(i, stage_sum[c] + 0.15, f"{stage_sum[c]:.2f}", ha="center", fontsize=7,
                color=TEXT)
    a1.set_ylabel("time (s)")
    a1.set_title(f"Time per stage, {size_label(ref_n, ref_d)}")
    a2.set_ylabel("share of the pipeline time (%)")
    a2.set_ylim(0, 100)
    a2.set_title("Share per stage (Amdahl)")
    handles, lbls = a1.get_legend_handles_labels()
    fig.legend(handles[::-1], lbls[::-1], loc="center right", bbox_to_anchor=(1.0, 0.55))
    fig.tight_layout(rect=(0, 0, 0.84, 1))
    fig.savefig(OUT / "time_breakdown.pdf")
    fig.savefig(OUT / "time_breakdown.png", dpi=200)
    plt.close(fig)
    print(f"wrote {OUT / 'time_breakdown'}.pdf/.png")


def simd():
    novec = pipeline_times(read("pipeline_d500_nosimd.csv"))
    configs = [(0, "sequential", C1), (16, "16 threads", C2)]
    fig, ax = plt.subplots(figsize=(4.6, 3.0))
    h = 0.36
    for k, (t, label, color) in enumerate(configs):
        ys = [i + (k - 0.5) * h for i in range(len(STAGES))]
        ratio = [novec[t][s] / ref[t][s] for s in STAGES]
        ax.barh(ys, ratio, height=h * 0.9, color=color, label=label)
        for y, r in zip(ys, ratio):
            ax.text(r + 0.03, y, f"{r:.2f}×", va="center", fontsize=7, color=TEXT)
    ax.axvline(1, color=TEXT_2, lw=0.8)
    ax.set_yticks(range(len(STAGES)))
    ax.set_yticklabels([STAGE_LABEL[s] for s in STAGES])
    ax.invert_yaxis()
    ax.set_xlim(0, 2.8)
    ax.set_xlabel("time without SIMD / time with SIMD")
    ax.set_title(f"Effect of vectorization, {size_label(ref_n, ref_d)}")
    ax.legend(loc="lower right")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.grid(True, axis="x", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    save(fig, "simd")


# ---------------------------------------------------------------- stage experiments
def series(rows, key, value, col="median"):
    pts = sorted((int(r["threads"]), float(r[col]), float(r["min"]), float(r["max"]))
                 for r in rows if r[key] == value)
    return [p[0] for p in pts], [p[1] for p in pts], [p[2] for p in pts], [p[3] for p in pts]


def line(ax, rows, key, value, color, label, marker="o", **kw):
    th, med, lo, hi = series(rows, key, value)
    ax.errorbar(th, med, yerr=[[m - l for m, l in zip(med, lo)], [h - m for m, h in zip(med, hi)]],
                color=color, marker=marker, label=label, capsize=2, elinewidth=1, **kw)


def reductions():
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.3), sharey=False)
    for ax, name in zip(axes, ("reductions_d100.csv", "reductions_d500.csv")):
        rows = read(name)
        n, d = dims(rows)
        th = sorted({int(r["threads"]) for r in rows})
        private = ["reduction", "local_critical", "local_atomic", "lock_coarse", "lock_fine"]
        lo = [min(float(r["median"]) for r in rows if r["variant"] in private and int(r["threads"]) == t) for t in th]
        hi = [max(float(r["median"]) for r in rows if r["variant"] in private and int(r["threads"]) == t) for t in th]
        ax.fill_between(th, lo, hi, color=NEUTRAL, alpha=0.6, lw=0)
        line(ax, rows, "variant", "reduction", TEXT, "private sums + combine\n(reduction, critical, atomic, locks)", lw=1.5)
        seq = [float(r["median"]) for r in rows if r["variant"] == "seq"]
        ax.axhline(sorted(seq)[len(seq) // 2], color=TEXT_2, lw=1, ls="--", label="sequential")
        line(ax, rows, "variant", "shared_padded", C1, "shared array, padded (alignas 64)", marker="s")
        line(ax, rows, "variant", "shared_interleaved", C2, "shared array, interleaved (false sharing)", marker="D")
        if any(r["variant"] == "atomic_every" for r in rows):
            line(ax, rows, "variant", "atomic_every", C3, "atomic on every element", marker="^")
            line(ax, rows, "variant", "lock_every", C4, "lock on every element", marker="v")
        log_y(ax)
        thread_axis(ax, th)
        ax.set_title(f"Column sums, {size_label(n, d)}")
        style(ax)
    axes[0].set_ylabel("time (s, log scale)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=(0, 0.17, 1, 1))
    fig.savefig(OUT / "reductions.pdf")
    fig.savefig(OUT / "reductions.png", dpi=200)
    plt.close(fig)
    print(f"wrote {OUT / 'reductions'}.pdf/.png")


def covariance_variants():
    colors = {"par_reduction": (C1, "private matrix + reduction", "o"),
              "par_critical": (C2, "private matrix + critical", "s"),
              "par_cols": (C3, "rows of C split, barrier per tile", "D"),
              "par_atomic": (C4, "atomic per block", "^")}
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.3))
    for ax, name in zip(axes, ("covariance_d500.csv", "covariance_d100.csv")):
        rows = read(name)
        n, d = dims(rows)
        th = sorted({int(r["threads"]) for r in rows if r["variant"] != "blocked_seq"})
        seq = [float(r["median"]) for r in rows if r["variant"] == "blocked_seq"][0]
        ax.axhline(seq, color=TEXT_2, lw=1, ls="--", label="sequential (blocked)")
        for v, (color, label, marker) in colors.items():
            if any(r["variant"] == v for r in rows):
                line(ax, rows, "variant", v, color, label, marker=marker)
        log_y(ax)
        thread_axis(ax, th)
        ax.set_title(f"Covariance, {size_label(n, d)}")
        style(ax)
    axes[0].set_ylabel("time (s, log scale)")
    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=(0, 0.12, 1, 1))
    fig.savefig(OUT / "covariance_variants.pdf")
    fig.savefig(OUT / "covariance_variants.png", dpi=200)
    plt.close(fig)
    print(f"wrote {OUT / 'covariance_variants'}.pdf/.png")


def first_touch():
    rows = read("normalize_d500.csv")
    n, d = dims(rows)
    fig, ax = plt.subplots(figsize=(4.6, 3.2))
    for phase, color, label in (("first", C2, "first write (fresh output, page faults)"),
                                ("steady", C1, "steady state (output already touched)")):
        sub = [dict(r, variant=r["function"] + r["phase"]) for r in rows]
        line(ax, sub, "variant", f"zscore_par{phase}", color, label)
    seq = [float(r["median"]) for r in rows if r["function"] == "zscore_seq" and r["phase"] == "steady"]
    ax.axhline(sorted(seq)[len(seq) // 2], color=TEXT_2, lw=1, ls="--", label="sequential, steady state")
    th = sorted({int(r["threads"]) for r in rows})
    thread_axis(ax, th)
    log_y(ax)
    ax.set_ylabel("time (s, log scale)")
    ax.set_title(f"z-score, {size_label(n, d)} (5.2 GB written)")
    ax.legend(loc="upper right")
    style(ax)
    save(fig, "first_touch")


def schedules():
    panels = [("schedules_stats_d500.csv", "variant", "rows_par", None, "statistics, by rows"),
              ("schedules_stats_d500.csv", "variant", "colmajor_par", None, "statistics, column-major copy\n(loop over 500 columns)"),
              ("schedules_normalize_d500.csv", "function", "zscore_par", "steady", "z-score"),
              ("schedules_covariance_d500.csv", "variant", "par_reduction", None, "covariance (reduction)")]
    threads = 8
    fig, axes = plt.subplots(1, 4, figsize=(7.2, 3.0), sharey=True)
    for ax, (name, key, value, phase, title) in zip(axes, panels):
        rows = [r for r in read(name) if r[key] == value and int(r["threads"]) == threads
                and (phase is None or r["phase"] == phase)]
        labels = [r["schedule"] + ("" if r["chunk"] == "0" else f",{r['chunk']}") for r in rows]
        t = [float(r["median"]) for r in rows]
        base = t[labels.index("static")]
        rel = [v / base for v in t]
        colors = [C2 if r > 1.2 else C1 for r in rel]
        ax.barh(range(len(rel)), rel, color=colors, height=0.7)
        for i, r in enumerate(rel):
            ax.text(r + 0.05, i, f"{r:.2f}", va="center", fontsize=7, color=TEXT)
        ax.axvline(1, color=TEXT_2, lw=0.8)
        ax.set_yticks(range(len(labels)))
        ax.set_yticklabels(labels)
        ax.invert_yaxis()
        ax.set_xlim(0, 4.9)
        ax.set_title(title, fontsize=8)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.grid(True, axis="x", color=GRID, lw=0.6)
        ax.set_axisbelow(True)
    fig.supxlabel(f"time relative to schedule(static), {threads} threads", fontsize=9)
    save(fig, "schedules")


def layout():
    rows = read("layout_d500.csv")
    n, d = dims(rows)
    fig, ax = plt.subplots(figsize=(4.6, 3.8))
    for v, color, label, marker in (("rows_par", C1, "by rows, reduction on arrays", "o"),
                                    ("bycols_par", C2, "by columns on row-major data", "s"),
                                    ("colmajor_par", C3, "on a column-major copy", "D"),
                                    ("transpose", C4, "making the column-major copy", "^")):
        line(ax, rows, "variant", v, color, label, marker=marker)
    th = sorted({int(r["threads"]) for r in rows})
    thread_axis(ax, th)
    log_y(ax)
    ax.set_ylabel("time (s, log scale)")
    ax.set_title(f"Column statistics and data layout, {size_label(n, d)}")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2)
    style(ax)
    save(fig, "layout")


for f in (speedup_stages, speedup_datasets, time_breakdown, simd, reductions,
          covariance_variants, first_touch, schedules, layout):
    f()
