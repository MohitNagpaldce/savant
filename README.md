# SAVANT — code-only research release

Peer-assisted prediction and aggregate-data reanalysis for **SAVANT: A Scale-Aware Framework for Predictive Performance Evaluation of Vector Database Systems**.

**Code is public-ready; data are not bundled.** The aggregate study data are available from the corresponding author upon reasonable request. Contact **Mohit Nagpal, mht.nagpal@gmail.com**. See [DATA_AVAILABILITY.md](DATA_AVAILABILITY.md).

## Scope

This release includes the released predictor, conventional baselines, peer-ratio and log-ridge comparators, common-support comparisons, error distributions, tie-aware rankings, conditional engine-cluster bootstrap, correction-free and pair-held-out checks, exclusion-invariance checks, and plotting scripts. It uses an external CSV loader instead of a Python module containing observations.

It is **not** the original database acquisition harness: it does not deploy engines, build vector indexes, issue benchmark queries, or reconstruct missing per-query traces. It does not establish that unperformed same-machine, tuned-IVF, native-filter, or sustained-load experiments have been completed.

## Install

Python 3.10–3.13 is targeted. From this directory:

```bash
python -m venv .venv
# Linux/macOS:
. .venv/bin/activate
# Windows PowerShell instead: .venv\Scripts\Activate.ps1
python -m pip install -U pip
python -m pip install -e ".[analysis,dev]"
```

`requirements-tested.txt` records the dependency versions actually used for local verification; it is not a multi-platform, hash-locked environment. Core prediction only needs `pip install -e .`.

## Without any dataset

```bash
savant-bench --help
python -m pytest -q
python -m build
python scripts/check_public_release.py
```

Tests create small **synthetic** inputs in temporary directories. They contain no study measurements, are not a replacement dataset, and are never used to substantiate the paper's results. Importing the package does not load or download data. Data-dependent commands fail clearly until the user supplies data.

## After receiving the aggregate files

Unpack approved files **outside this repository**. The path passed as `--data-dir` must directly contain `corpus/` and optionally `predictions/`, not an executable `corpus.py` file. No network download is performed.

```bash
savant-bench validate --data-dir /private/savant-data
savant-bench predict --data-dir /private/savant-data --engine qdrant --metric p50 --calibration sift1m --target bigann10m
savant-bench predict --data-dir /private/savant-data --engine qdrant --metric p50 --calibration sift1m --target bigann10m --no-target-peers
savant-bench reanalyze --data-dir /private/savant-data --output /private/savant-results
savant-bench check-exclusion --data-dir /private/savant-data --output /private/savant-results
```

An alternative to passing `--data-dir` is to set `SAVANT_DATA_DIR`. The loader validates the complete study-format aggregate corpus even when evaluating the no-peer variant; that variant does not *use* target peer outcomes in its prediction.

For the two additional workflow/cost illustrations:

```bash
# Linux/macOS; Windows PowerShell: $env:SAVANT_DATA_DIR="..."
export SAVANT_DATA_DIR=/private/savant-data
export SAVANT_OUTPUT_DIR=/private/savant-results
python scripts/make_measurement_figures.py
```

`reanalyze` generates comparison and clustered-sensitivity plots. A received reference `predictions/prediction_cells.csv` is optional: if absent, original-export numerical verification is explicitly marked unavailable rather than silently claimed. See [REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md) for output details and limitations.

## Scientific interpretation

- Full correction uses target-scale outcomes of other engines. It is not calibration-only prediction.
- Holding out an engine removes its own target outcomes across both pairs; it does not establish external validation.
- HNSW query growth is a working approximation. Linear IVF growth assumes fixed lists and probes.
- The primary code preserves the released QPS correction in the latency denominator. A separate output-space sensitivity exposes this limitation; the primary implementation is not silently replaced.
- Correction-free and pair-held-out variants are reanalyses, not newly acquired benchmarks.
- The engine-cluster bootstrap conditions on fixed predictions; it does not refit shared corrections or establish population confidence.
- The dataset transitions also change hardware and data distribution. More target cores do not imply a conservative lower bound on degradation.
- Legacy ablation switches remain for compatibility, not as evidence of isolated component contributions.

## GitHub preparation

1. Review author identity, MIT licensing, data-access wording, and the code audit in `docs/VERIFICATION.md`.
2. Run the dataset-free checks above. Keep private inputs and generated results outside the project.
3. Create a new empty repository in your own account and upload these files, including `.github/` and `.gitignore`.
4. Enable the included GitHub Actions workflow. It tests with synthetic inputs only and needs no secrets or private dataset access.
5. If publishing a tagged release, create the real tag/archive first; only then add its genuine URL or DOI to citation/manuscript metadata.

Do not publish any existing data-bearing Git history. A `.gitignore` rule does not remove files already tracked or present in earlier commits. This ZIP contains no Git history, credentials, bundled datasets, original manuscript PDFs, or Turnitin report.

## License and attribution

Code is MIT-licensed; the license is retained from the supplied source. Data access does not grant MIT rights over third-party datasets. Original predictor and revision-analysis code are retained with documentation and external-input adaptation; new loader, CLI, and release tests are additions to this code-only version. See `CITATION.cff` and `CHANGELOG.md`.
