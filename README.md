# Satellite telemetry pre-processing with OpenMP and SIMD

A C++20 pipeline that pre-processes a large numeric matrix of `N` samples × `D` features, in a
sequential and a parallel (OpenMP + SIMD) version. It is applied to satellite telemetry: each row is
a time instant, each column is a sensor.

Mid-term project for the course *Parallel Programming for Machine Learning*, University of Florence,
2026-27. Topic: "Normalization + pre-processing".

| Stage | What it computes | Parallel strategy |
|---|---|---|
| 1. Statistics | mean, standard deviation, min and max of every column (corrected two-pass, Kahan summation) | `omp for` on rows, `reduction` on arrays, `omp simd` on columns |
| 2. Normalization | z-score (min-max is also available) | `omp parallel for` on rows, `omp simd` on columns |
| 3a. Covariance | `ZᵀZ / N`, upper triangle, 4 rows at a time | private matrix per thread, array `reduction` |
| 3b. Power iteration | first principal component | one parallel region: matrix-vector product, norm reduction, normalization |
| 3c. Projection | one PCA score per sample | `omp parallel for` on rows |

## Results

Intel Core i7-13620H (6 P-cores + 4 E-cores, 16 hardware threads), 32 GB DDR5-5200, WSL 2 with
Ubuntu 26.04, g++ 15.2. Medians of 5 runs after warm-up, computation only (no I/O).

| Data set | N × D | Sequential | Best parallel | Speedup |
|---|---|---|---|---|
| Synthetic (reference) | 1.3·10⁶ × 500 | 10.25 s | 2.10 s (16 threads) | **4.9×** |
| Synthetic | 10⁶ × 100 | 0.485 s | 0.127 s (8 threads) | 3.8× |
| ESA Mission1 (in place) | 14.7·10⁶ × 76 | 4.45 s | 1.25 s (32 threads; 1.26 s with 8) | 3.6× |

![Speedup of each stage](results/figures/speedup_stages.png)

Statistics, z-score and projection are limited by memory bandwidth and stop scaling at about 8
threads. The covariance is limited by computation and keeps improving up to 16 threads. The roofline
shows the two groups:

![Roofline of the pipeline stages](results/figures/roofline.png)

## Requirements

- Linux on x86-64 with **AVX2 and FMA** (`peak_flops` needs them). Tested on WSL 2, Ubuntu 26.04.
- g++ with OpenMP (tested with 15.2) and CMake ≥ 3.20.
- Python 3 with NumPy, pandas, scikit-learn and Matplotlib, for data preparation, validation and
  figures (tested with NumPy 2.3.5, pandas 2.3.3, scikit-learn 1.7.2).
- Optional: clang++ with libomp and Archer (tested with LLVM 21), for the data race checks.

On Ubuntu:

```bash
sudo apt install g++ cmake python3-numpy python3-pandas python3-sklearn python3-matplotlib clang libomp-dev
```

Memory: the reference matrix needs about 10 GB of free RAM (input and output), and so does the full
ESA matrix (one matrix, normalized in place). The quick start needs about 2 GB.

## Quick start

Build:

```bash
cmake -S . -B build
```

```bash
cmake --build build -j
```

Generate a synthetic 10⁶ × 100 matrix (800 MB, `data/synthetic.bin`):

```bash
python3 scripts/generate_synthetic.py
```

Run the sequential and the parallel pipeline, and compare their results:

```bash
OMP_NUM_THREADS=8 ./build/pca data/synthetic.bin
```

## Build variants

| Build | Configure command | Used for |
|---|---|---|
| Measurement | `cmake -S . -B build` | all timings (`-O3 -march=native -fopenmp`) |
| No SIMD | `cmake -S . -B build-novec -DENABLE_SIMD=OFF` | comparison without vectorization |
| ThreadSanitizer | `CXX=clang++ cmake -S . -B build-tsan -DCMAKE_BUILD_TYPE=Debug -DCMAKE_CXX_FLAGS="-fsanitize=thread -g -O1"` | data race checks |

Compile each one with `cmake --build <directory> -j`. `-fno-tree-vectorize` alone does not disable
the loops marked `omp simd`, so `ENABLE_SIMD=OFF` also empties those directives
([src/simd.hpp](src/simd.hpp)).

## Data

Matrices are not stored in the repository. They are generated in `data/` in a simple binary format:
`N` and `D` as `int64`, then `N·D` `float64` values, row by row. C++ and Python read the same files.

### Synthetic data

The generator has a fixed seed (42). The matrix contains cases with a known answer: a constant column,
a column centred on 10⁸, and ten correlated columns driven by a hidden orbital signal.

| File | Size | Command |
|---|---|---|
| `synthetic.bin` | 10⁶ × 100, 0.8 GB | `python3 scripts/generate_synthetic.py` |
| `synthetic_d500.bin` | 10⁶ × 500, 4 GB | `python3 scripts/generate_synthetic.py --rows 1000000 --cols 500 --out data/synthetic_d500.bin` |
| `synthetic_n1300k_d500.bin` | 1.3·10⁶ × 500, 5.2 GB | `python3 scripts/generate_synthetic.py --rows 1300000 --cols 500 --out data/synthetic_n1300k_d500.bin` |
| `synthetic_tsan.bin` | 20 000 × 100, 16 MB | `python3 scripts/generate_synthetic.py --rows 20000 --cols 100 --out data/synthetic_tsan.bin` |

### ESA Anomaly Dataset, Mission1

76 channels of real telemetry over 14 years. The samples are irregular in time, so they are resampled
once on a fixed 30 s grid with a zero-order hold, following the
[ESA-ADB benchmark](https://github.com/kplabs-pl/ESA-ADB). Channels 4–11 are monotonic counters and are
replaced by their differences. This step is never part of the timings.

1. Download `ESA-Mission1.zip` (3.8 GB) from [Zenodo](https://doi.org/10.5281/zenodo.12528696) into
   `data/esa/`.

2. Check the file. The MD5 must be `80750189d171f5f398fb3d96c49df12b`:

   ```bash
   md5sum data/esa/ESA-Mission1.zip
   ```

3. Unpack it, so that the channels are in `data/esa/ESA-Mission1/channels/`:

   ```bash
   python3 -m zipfile -e data/esa/ESA-Mission1.zip data/esa/
   ```

4. Resample (about 4 minutes; the output is 14 728 320 × 76, 9 GB):

   ```bash
   python3 scripts/prepare_esa.py data/esa/ESA-Mission1 data/esa_mission1.bin
   ```

5. Run the pipeline with the z-score computed in place, so that only one matrix is in memory:

   ```bash
   OMP_NUM_THREADS=8 ./build/pca data/esa_mission1.bin --inplace
   ```

The channel files are Python pickles, which can execute code when opened: use only the official
archive, after checking its MD5. `--start` and `--end` select a shorter period, for example
`--start 2005-01-01 --end 2006-01-01`.

## Programs

Every program prints its timings. The experiment programs can also append them to a CSV file.

| Program | Purpose | Arguments |
|---|---|---|
| `pca` | whole pipeline, time of each stage | `<matrix> [--seq] [--par] [--inplace] [--csv FILE] [--save PREFIX]` |
| `stats` | column statistics | `<matrix> [results file]` |
| `stats_precision` | two-pass vs Welford, `float` vs `double` | `<matrix> <output directory>` |
| `normalize` | z-score and min-max, first write vs steady state | `<matrix> [--csv FILE] [--save PREFIX]` |
| `covariance` | critical, reduction, atomic, split by columns | `<matrix> [--csv FILE] [--save PREFIX] [variant ...]` |
| `reduction_variants` | reduction strategies, locks, false sharing | `<matrix> [csv] [variant ...]` |
| `layout` | access by rows, by columns, column-major copy | `<matrix> [csv] [variant ...]` |
| `bandwidth` | memory bandwidth (STREAM-like) | `[array length] [csv]` |
| `peak_flops` | peak FLOP/s, AVX2 and scalar | `[iterations] [csv]` |
| `frequency` | real clock frequency of the cores | `[million iterations] [csv]` |
| `check_load` | prints some elements, to compare with `scripts/check_load.py` | `<matrix>` |

### Parameters

| Parameter | Values used | Meaning |
|---|---|---|
| `OMP_NUM_THREADS` | 1, 2, 4, 8, 16, 32 | number of threads |
| `OMP_SCHEDULE` | `static`, `dynamic`, `guided`, with chunk 1, 64, 4096 (covariance: also 8) | loop schedule. Always set it: the default of libgomp is `dynamic,1`, which is slow here |
| `ENABLE_SIMD` (CMake) | `ON`, `OFF` | vectorization |
| `--rows`, `--cols`, `--seed` (generator) | see [Synthetic data](#synthetic-data) | matrix size and seed |
| `PCA_PRINT_RUNS=1` | — | `pca` prints every single run |

`pca` ignores `OMP_SCHEDULE`: it uses `static` for the memory-bound stages and `dynamic,8` for the
covariance.

## Validation

The results are compared with NumPy and scikit-learn (`StandardScaler`, `MinMaxScaler`, `PCA`). For
example, for the whole pipeline:

```bash
./build/pca data/synthetic.bin --par --save data/check
```

```bash
python3 scripts/validate_pca.py data/synthetic.bin data/check
```

`validate_stats.py`, `validate_normalize.py` and `validate_covariance.py` check the single stages in
the same way.

Every parallel program is also run under ThreadSanitizer with Archer before any measurement. The path
of `libarcher.so` depends on the LLVM version:

```bash
TSAN_OPTIONS=ignore_noninstrumented_modules=1 OMP_TOOL_LIBRARIES=/usr/lib/llvm-21/lib/libarcher.so OMP_NUM_THREADS=4 ./build-tsan/pca data/synthetic_tsan.bin --par
```

The final measurements have 0 warnings
([tsan.txt](results/final/20261217-1354/tsan.txt)).

## Reproducing the measurements

[scripts/run_final.sh](scripts/run_final.sh) runs the ThreadSanitizer checks and then every experiment
in one session, in about one hour. It needs the four synthetic matrices, the ESA matrix, clang++ and
Archer. Connect the power supply, choose the maximum performance mode, close the other applications,
and run:

```bash
scripts/run_final.sh
```

The output goes to `results/final/<date-time>/`: CSV files, full log, and a description of the machine
(`environment.txt`). The script stops if the repository has uncommitted changes, so that every result
belongs to a commit. To run only some parts:

```bash
PARTS="build roofs pipeline" scripts/run_final.sh
```

The figures are drawn from the CSV files:

```bash
python3 scripts/plot_results.py results/final/20261217-1354 results/figures
```

```bash
python3 scripts/plot_roofline.py results/final/20261217-1354 results/figures/roofline
```

## Repository structure

```
src/                           C++ code: pipeline stages, experiments, benchmarks
scripts/                       Python and Bash: data preparation, validation, measurements, figures
results/final/20261217-1354/   official measurements, used for all the numbers above
results/figures/               figures of the report (PDF and PNG)
results/                       other files: earlier measurements made during development
report/notes.md                development notes: decisions and reasons (in Italian)
data/                          matrices (not in the repository)
```

The earlier measurements were taken with the CPU in energy saver mode (about 3.1 GHz instead of 4.7):
their absolute times must not be compared with the official ones.

## Dataset citation

The ESA Anomaly Dataset is distributed under the
[CC BY 3.0 IGO](https://creativecommons.org/licenses/by/3.0/igo/) licence. This project resamples it as
described above and does not redistribute it.

```bibtex
@dataset{de_canio_2024_12528696,
  author    = {De Canio, Gabriele and Kotowski, Krzysztof and Haskamp, Christoph},
  title     = {{ESA Anomaly Dataset}},
  month     = jun,
  year      = 2024,
  publisher = {European Space Agency},
  version   = {1.0},
  doi       = {10.5281/zenodo.12528696},
  url       = {https://doi.org/10.5281/zenodo.12528696}
}

@article{kotowski2026european,
  author  = {Kotowski, Krzysztof and Haskamp, Christoph and Andrzejewski, Jacek and Ruszczak, Bogdan and Nalepa, Jakub and Lakey, Daniel and Collins, Peter and Martinez Heras, Jose and De Canio, Gabriele},
  title   = {{European Space Agency Dataset and Benchmark for Real-World Anomaly Detection in Spacecraft Time Series}},
  journal = {Journal of Data-centric Machine Learning Research},
  year    = {2026},
  url     = {https://data.mlr.press/assets/pdf/v03-23.pdf}
}
```
