# Reproduction guide

Python 3.12.10 on Windows was used for this build. The supplied data, verification tests and scorer work offline after the requirements are installed. No GPU or model service is required. Run commands from this directory.

## Check the supplied build

```sh
python -m venv .venv
```

Activate the environment with `.venv\Scripts\Activate.ps1` in PowerShell or `source .venv/bin/activate` in a POSIX shell.

```sh
python -m pip install -r requirements.txt
python -m unittest -v test_pipeline
python verify.py
```

The verifier checks SHA-256 for all 32 supplied data and result files, the split rules for the 14 transferred grids and the model's source papyri. It fails if an input file is missing. The seven small tests exercise patch inversion, broken mesh cells, coordinate direction, label aggregation, quarantine of mixed validation cells, tied scores and the output writer.

## Rebuild from public products

Use a fresh working copy. This command writes new data and reports inside that copy. It checks 960 files totaling 887,969,496 bytes. It uses one thread for CPU-intensive kernels. Allow at least 3 GB of free storage for inputs, local tables and working files.

```sh
python rebuild.py --fetch
```

The downloader accepts only HTTPS links for the pinned public sources and checks byte counts and SHA-256 before use. A mismatch means the archive differs from this snapshot. Keep the reference manifest intact. If the input files are already in `raw/`, omit `--fetch`. Empty Zarr chunks absent from the original public listings are explicitly recorded in `complete_empty.json`. Other missing files are errors.

| Step | Output |
| --- | --- |
| align.py | Geometry lookup and four common evaluation frames |
| release.py | CT-supported observations in dataset/ and results/data.csv |
| roundtrip.py | Five comparisons to the original native annotations |
| screen.py | Coverage screen on 46 paired surfaces |
| extend.py | Eight sparse proposal sets, exclusion counts and retrospective validation |
| fit_weights.py | Four ranking coefficients fitted with PHerc. 814 only |
| score.py | Precision-recall curves and direct mask counts |
| sensitivity.py | Repeat pooled AP after removing each surface or object |
| verify.py --geometry | Recomputed cross-surface distances and split checks |

A fresh rebuild produced the same arrays and summary tables on the development machine. To check exact bytes run `python verify.py`. Tiny floating-point or ZIP metadata differences are possible across Python, BLAS and library versions. Compare per-array values and tabulated counts when diagnosing differences.

## Run a real example

After downloading the pinned inputs, run

```sh
python ranker.py --reader-v3 raw/20250919125754_reader-v3.jpg --ink9um raw/20250919125754_ink9um.jpg --argus-v3 raw/20250919125754_argus-v3.jpg --reader-v4 raw/20250919125754_reader-v4.jpg --out example-output
```

Read `score.tif` as uint16 and divide by 65,535 for a relative score. The masks use 255 for selected pixels. The disagreement map stores the highest minus the lowest input intensity. All products preserve the original input width, height and orientation.

## Use the supervision

```python
from pathlib import Path
from export_training import arrays

grid = arrays(Path("dataset/20260226000000.npz"))
target = grid["target"]
observed = grid["train"].astype(bool)
assert not (observed & grid["validation"].astype(bool)).any()
print(target[observed].mean())
```

Use only observed cells in a training loss. Values in `target` are fractions, so they may be between zero and one. The default loader does not assign the unflagged papyri without a validation file to training. See [split details](DATA.md). 

## Write Zarr v2

Use a separate environment for this optional export. Zarr v2 requires an older numcodecs than the annotation reader. With only the export dependencies installed, run

```sh
python -m pip install -r requirements-export.txt
python export_training.py dataset/20260226000000.npz aligned.zarr
python export_training.py weak/20250930083742.npz candidates.zarr
```

The output is a group of chunked y, x arrays. For weak labels, the class codes are 0 for unknown, 1 for estimated background and 2 for estimated ink. The export refuses to overwrite an existing destination. Keep these experimental arrays separate from the supervised data.
