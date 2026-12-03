# Local release verification

- Local Python: 3.13.16.
- Dataset-free tests: **25 passed**.
- Source audit: passed; no data/result exports, manuscript PDFs, Turnitin report or legacy measurement tables in the public source tree.
- Source distribution and wheel: built successfully and inspected for excluded data-bearing extensions/directories.
- External-loader integration: all original export-backed fields matched the legacy corpus when the authorized files were loaded from a separate private directory.
- Private reanalysis and exclusion-invariance checks: passed. Neither inputs, derived tables, plots nor private console logs are distributed here.
- Synthetic tests exercise validation, absence-of-data errors, lazy loading, coefficient clipping, correction placement, missing cells, singleton fallbacks, held-out-engine/pair exclusion, CLI, balanced common support, and reanalysis without a reference export.
- Remote GitHub Actions: **not run**; the included matrix runs only after the author publishes the repository.
- No remote repository, release tag, archive DOI, dataset publication or journal submission was created.

Data access remains by reasonable request. This verifies aggregate-analysis implementation and packaging, not original measurement acquisition or missing experiments. The source audit is a limited safeguard, not a comprehensive secret/history scanner.
