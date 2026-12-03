# Reproducibility boundaries

## Data-independent checks

Installation, package import, help, packaging, synthetic tests and the public-release file audit can run without restricted files. GitHub Actions executes these checks only. Generated test CSVs are temporary toy inputs, not study data and not evidence for empirical claims.

## Data-dependent reconstruction

After authorized receipt of the aggregates, `savant-bench reanalyze` writes predictions, peer audit, common-support and all-support error summaries, transfer sensitivities, exact rankings, engine-cluster intervals, fit diagnostics, coverage differences, a diagnostic concurrency cost table, plots and a run manifest to the explicitly selected output directory. Keep this directory outside the public repository.

The run manifest records Python/NumPy/pandas versions, seed, bootstrap replicate count, and whether an original reference prediction export was available. Core code retains the released predictor while separately labelling B4/B5 and sensitivity variants. `check-exclusion` verifies that perturbing the held-out engine's target outcomes or the held-out pair's target observations does not affect the relevant forecast/correction. It is an analysis-integrity check, not independent campaign validation.

The bootstrap resamples whole engine clusters with fixed predictions; it does not refit shared corrections or account for missing measurement repeats. Pair-held-out correction is limited transfer between existing transitions, not external scale-ratio/version/hardware validation. Rank ties use winner-set intersection and Kendall tau-b.

The additional script regenerates workflow and cost illustrations from the authorized aggregates. Precomputed paper graphics, the manuscript, and empirical result tables are intentionally not distributed. This source tree does not contain every original acquisition/plotting asset, and should not be described as a fully rerunnable database campaign.

## Not supplied or established

The original engine-deployment/acquisition harness, raw vectors, query traces, complete environment/image digests, independent repeats, a public archived dataset DOI, and the requested new controlled experiments are not supplied. A request-based data policy does not itself satisfy a reviewer's request for an immutable public data archive. The author should discuss that change with the editor.

## Public release procedure

Run `python scripts/check_public_release.py`; inspect the built wheel and source archive before upload. The file audit detects prohibited extensions, data directories and legacy top-level observation assignments; it is a safeguard, not a general-purpose secret scanner. Review all files and any Git history manually. Do not add private data, manifests revealing private records, or generated per-cell outputs to a public commit.
