#!/usr/bin/env python3
"""Resample the ESA Anomaly Dataset (Mission1) onto a fixed time grid and save it in the
binary matrix format of matrix_io.py (rows = time instants, columns = channels).

Run once, before any measurement; nothing here is timed.

Source: ESA Anomaly Dataset, Mission1 (Zenodo record 12528696, CC BY 3.0 IGO),
benchmark code github.com/kplabs-pl/ESA-ADB. Unpack ESA-Mission1.zip first; the
telecommands folder is not needed.

Method (same as ESA-ADB, notebooks/data-prep/Mission1_semisupervised_prep_from_raw.py):
  - one sample every STEP seconds (default 30 s);
  - zero-order hold: the value at grid time t is the last original sample taken at or
    before t; grid points before a channel's first sample take its first value;
  - channels 4-11 are monotonic counters: they are replaced by their difference between
    consecutive samples (as ESA-ADB does), otherwise they would dominate variance and PCA.

Memory: the full matrix is ~9 GB. Each channel is resampled on its own into a temporary
column file; the columns are then copied into the row-major output one block of rows at
a time, so the script never holds more than one channel and one block in RAM.

Usage:
  python3 scripts/prepare_esa.py <ESA-Mission1 dir> <output .bin> [--step 30]
                                 [--start 2000-01-01] [--end 2014-01-01] [--check 3]
Also writes <output>.columns.csv (column index -> channel, subsystem, unit) and prints
the grid (start, step, N).
"""
import argparse
import csv
import shutil
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

from matrix_io import HEADER_BYTES

MONOTONIC_CHANNELS = range(4, 12)   # channel_4 ... channel_11 (ESA-ADB preprocessing)
ROWS_PER_BLOCK = 1 << 20            # rows copied at a time when assembling the output


def channel_number(path):
    return int(path.stem.split("_")[1])


def load_channel(path):
    """Return (times in ns as int64, values as float64) of one channel, sorted by time."""
    # The channel files are pandas pickles (as ESA-ADB reads them). Unpickling runs code
    # from the file: only use the official archive (check its MD5 against Zenodo).
    df = pd.read_pickle(path)
    t = df.index.to_numpy(dtype="datetime64[ns]").astype(np.int64)
    v = df.iloc[:, 0].to_numpy(dtype=np.float64)
    if not np.all(np.diff(t) >= 0):
        order = np.argsort(t, kind="stable")
        t, v = t[order], v[order]
    if channel_number(path) in MONOTONIC_CHANNELS:
        v = np.diff(v, append=v[-1])   # same as ESA-ADB: last difference is 0
    return t, v


def zero_order_hold(t, v, grid):
    """Value of the last sample at or before each grid time (first value before the start)."""
    idx = np.searchsorted(t, grid, side="right") - 1
    np.maximum(idx, 0, out=idx)
    return v[idx]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("source", type=Path, help="unpacked ESA-Mission1 directory")
    ap.add_argument("output", type=Path, help="output matrix file (.bin)")
    ap.add_argument("--step", type=float, default=30.0, help="grid step in seconds (default 30)")
    ap.add_argument("--start", help="first grid time (default: first sample, floored to the step)")
    ap.add_argument("--end", help="grid end, excluded (default: last sample)")
    ap.add_argument("--check", type=int, default=3, help="channels re-checked with pandas (default 3)")
    args = ap.parse_args()

    t_begin = time.time()
    channels_dir = args.source / "channels"
    paths = sorted(channels_dir.glob("channel_*.zip"), key=channel_number)
    if not paths:
        raise SystemExit(f"no channel_*.zip in {channels_dir}")
    info = {}
    with open(args.source / "channels.csv", newline="") as f:
        for row in csv.DictReader(f):
            info[row["Channel"]] = row

    step_ns = int(round(args.step * 1e9))

    # pass 1: time range of all channels (only the first and last time of each are needed,
    # but reading the index is the expensive part, so the columns are built in pass 2)
    if args.start is None or args.end is None:
        first, last = [], []
        for p in paths:
            t, _ = load_channel(p)
            first.append(t[0])
            last.append(t[-1])
        lo = min(first) if args.start is None else pd.Timestamp(args.start).value
        hi = max(last) + 1 if args.end is None else pd.Timestamp(args.end).value
    else:
        lo, hi = pd.Timestamp(args.start).value, pd.Timestamp(args.end).value
    lo = lo // step_ns * step_ns                       # floor to the step, like ESA-ADB
    grid = np.arange(lo, hi, step_ns, dtype=np.int64)
    N, D = len(grid), len(paths)
    print(f"grid: {pd.Timestamp(grid[0])} .. {pd.Timestamp(grid[-1])}, step {args.step:g} s, "
          f"N = {N}, D = {D}, output {(16 + 8 * N * D) / 1e9:.2f} GB")

    # pass 2: resample each channel into a temporary column file
    tmp = Path(tempfile.mkdtemp(prefix="esa_cols_", dir=args.output.parent))
    try:
        cols = []
        for j, p in enumerate(paths):
            t, v = load_channel(p)
            col = np.lib.format.open_memmap(tmp / f"{j}.npy", mode="w+", dtype=np.float64, shape=(N,))
            col[:] = zero_order_hold(t, v, grid)
            col.flush()
            del col
            cols.append(tmp / f"{j}.npy")
            print(f"  {p.stem:<11} {len(t):>9} samples -> column {j}", flush=True)

        # pass 3: copy the columns into the row-major output, one block of rows at a time
        columns = [np.load(c, mmap_mode="r") for c in cols]
        with open(args.output, "wb") as f:
            np.array([N, D], dtype=np.int64).tofile(f)
            block = np.empty((ROWS_PER_BLOCK, D), dtype=np.float64)
            for r0 in range(0, N, ROWS_PER_BLOCK):
                r1 = min(r0 + ROWS_PER_BLOCK, N)
                for j, c in enumerate(columns):
                    block[: r1 - r0, j] = c[r0:r1]
                block[: r1 - r0].tofile(f)
        del columns
    finally:
        shutil.rmtree(tmp)

    with open(args.output.with_suffix(".columns.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["column", "channel", "subsystem", "physical_unit", "group", "target", "derivative"])
        for j, p in enumerate(paths):
            row = info.get(p.stem, {})
            w.writerow([j, p.stem, row.get("Subsystem", ""), row.get("Physical Unit", ""),
                        row.get("Group", ""), row.get("Target", ""),
                        int(channel_number(p) in MONOTONIC_CHANNELS)])

    # checks: file size and shape, no NaN, and an independent pandas resampling of a few channels
    assert args.output.stat().st_size == HEADER_BYTES + 8 * N * D
    header = np.fromfile(args.output, dtype=np.int64, count=2)
    assert tuple(header) == (N, D)
    # memory-mapped: the checks read the file without loading 9 GB at once
    X = np.memmap(args.output, dtype=np.float64, mode="r", offset=HEADER_BYTES, shape=(N, D))
    n_nan = sum(int(np.isnan(X[r:r + ROWS_PER_BLOCK]).sum()) for r in range(0, N, ROWS_PER_BLOCK))
    print(f"NaN values: {n_nan}")
    rng = np.random.default_rng(0)
    for j in rng.choice(D, size=min(args.check, D), replace=False):
        s = pd.read_pickle(paths[j]).iloc[:, 0].astype(np.float64).sort_index(kind="stable")
        if channel_number(paths[j]) in MONOTONIC_CHANNELS:
            s[:] = np.diff(s.to_numpy(), append=s.iloc[-1])
        s = s[~s.index.duplicated(keep="last")]   # reindex needs unique times; last one wins, as above
        ref = s.reindex(pd.DatetimeIndex(grid), method="ffill").to_numpy()
        # grid points before the first sample: pandas leaves NaN; here they take the first value
        before = np.isnan(ref)
        ref[before] = s.iloc[0]
        ok = np.array_equal(ref, X[:, j])
        print(f"  check {paths[j].stem}: pandas reindex(ffill) {'identical' if ok else 'DIFFERENT'}")
        if not ok:
            raise SystemExit("resampling check failed")
    print(f"done in {time.time() - t_begin:.0f} s")


if __name__ == "__main__":
    main()
