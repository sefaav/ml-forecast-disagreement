# Reproducibility

This page states what an authorised researcher needs to rerun the study,
in which order, and what has and has not been validated. Commands, file
layouts and removal rules are in [data/README.md](../data/README.md);
definitions and decision rules are in
[pre_analysis_plan.md](pre_analysis_plan.md).

## What is public and what stays local

| Material | Where | Shared |
|---|---|---|
| Code, tests, configuration, protocol and documentation | repository | yes |
| Licensed CRSP extract and every derived stock-level file | `data/` | never ([data governance](data_governance.md)) |
| Published result sets (aggregates, manifests) | `data/diagnostics/` | not committed |
| Working paper and its table generator | `paper/manuscript/` | not yet released |

## Environment

- Tested environment: Python 3.13.7 on Windows, pinned in
  `requirements-lock.txt`; installation commands in the [README](../README.md).
- CI (`.github/workflows/tests.yml`): Ubuntu, Python 3.13, CPU-only PyTorch
  2.14.1, scikit-learn 1.9.1, LightGBM 4.7.0, pandas 2.2.3 and 3.0.2.
- `wrds` 3.5 (CRSP extraction only) requires `pandas < 2.3`.
- Seeds are fixed in `configs/baseline.yaml` and module constants: tuning
  seed 0 for Random Forest, LightGBM and the MLP; bootstrap seeds derived
  from `SeedSequence([0, year, replica])`; LightGBM `deterministic=True`;
  PyTorch deterministic algorithms on CPU; design-evidence simulations
  `default_rng(20261109)`. Thread counts are not pinned, so results are
  expected to be reproducible within a fixed software and hardware
  environment (pre-analysis plan), not bit-for-bit across platforms.

## Data

- **CRSP** (licensed, through WRDS): CRSP Stock (Annual), Stock Version 2
  (CIZ), monthly stock file `crsp.stkmthsecuritydata` (WRDS schema
  `crsp_a_stock`;
  [WRDS product page](https://wrds-www.wharton.upenn.edu/dynamic-query-form/crsp_a_stock/stkmthsecuritydata/)),
  downloaded by `crsp-extract` (`wrds` 3.5.0) on 2026-10-18. The extract
  covers 1925-12-31 to 2025-12-31 with 5,240,606 rows, as WRDS reports for
  this product (last updated 2026-07-16). The local `_manifest.json` records
  the dates and the rows per year, which `build` checks.
- A local SHA-256 inventory of the 101 yearly files and the manifest
  (`data/provenance/`, not committed) identifies the exact files used; run
  from the repository root,
  `sha256sum -c data/provenance/crsp_stkmthsecuritydata.sha256` rechecks
  them. It records file identity, not a CRSP release identifier, which the
  extraction does not record; a new extraction returns the version WRDS
  serves at that time and will generally differ.
- **OSAP** (public): October 2025 release, version 2.0.0, pinned by SHA-256
  in `configs/baseline.yaml`; `build` rejects any other file
  ([data pipeline](data_pipeline.md)).

## Execution order

All commands run from the repository root as `python -m <module>`; every
stage accepts `--config` and `--data-dir`. Outputs are under `data/`.

| Stage | Module | Main outputs |
|---|---|---|
| 1. CRSP extract (OSAP by hand) | `disagreement.data crsp-extract` | `raw/crsp/stkmthsecuritydata/` |
| 2. Universe, panel, validation | `disagreement.data build` | `processed/universe/`, `processed/panel/` |
| 3. Target | `disagreement.data target` | `processed/target/` |
| 4–5. Model selection, OOS forecasts, bootstrap replicas | `disagreement.walkforward.forecast` | `processed/oos_predictions/` |
| 6. Family and ensemble signals | `disagreement.signals.family`, `.ensemble` | `processed/family_signals/`, `processed/ensemble_signals/` |
| 7. Between- and within-family dispersion | `disagreement.signals.between`, `.within` | `processed/between_family_disagreement/`, `processed/within_family_uncertainty/` |
| 8. Conditional disagreement, H2 controls | `disagreement.signals.conditional`, `disagreement.controls.h2` | `processed/conditional_disagreement/`, `processed/h2_controls/` |
| 9. Diagnostics | `disagreement.diagnostics.mechanical_bias`, `.design_evidence`, `.forecast_performance --execute` | `diagnostics/mechanical_bias/`, `design_evidence/`, `forecast_performance/` |
| 10. H1–H3 inference | `disagreement.inference.run --execute` | `diagnostics/inference/` |
| 11. H1 robustness | `disagreement.inference.robustness --execute` | `diagnostics/h1_robustness/` |
| 12. H4 and backtest | `disagreement.inference.h4 --execute` | `diagnostics/h4/` |
| 13. Manuscript tables | `python paper/manuscript/make_tables.py` | `paper/manuscript/tables/` |

Stages 4–8 run per OOS year (`--year`), and stage 4 also per family
(`--family`). Without `--execute`, the forecast-performance diagnostic and
stages 10–12 only report what they would run and read no outcome. Stages
11 and 12 read the result sets of stages 10 and 11 from their default
locations, so those must be published there. Stage 13
reads the published aggregates of the forecast-performance diagnostic and
stages 10–12 and contains no estimation.

## Integrity checks

- `build` checks the CRSP extract against its manifest and the OSAP file
  against its pinned hash. Stages 4–8 write each year atomically with a
  sidecar recording upstream hashes; the H2-controls loader enforces its
  recorded input and output hashes.
- Stages 10–12 hash their inputs before and after reading them, stage and
  verify their result set, and publish it by renaming. Inside the
  repository they accept only the Git-ignored output areas (`data/`,
  `experiments/results/`). Stage 10 replaces a result set only with
  `--replace`; stages 11 and 12 never replace one. Stage 11 verifies the
  stage-10 results it reads, and stage 12 those of stages 10 and 11.
- A published result set can be rechecked, including every recorded input
  hash, without rerunning anything:

```
.venv\Scripts\python -c "from disagreement.data.config import DataPaths, DEFAULT_DATA_DIR, DEFAULT_CONFIG; from disagreement.inference import output, robustness, h4; p = DataPaths(DEFAULT_DATA_DIR); output.verify_published(output.default_output_dir(p), p, DEFAULT_CONFIG); robustness.verify_robustness(robustness.default_output_dir(p), p, DEFAULT_CONFIG); h4.verify_h4(h4.default_output_dir(p), p, DEFAULT_CONFIG); print('verified')"
```

## What has been validated

- **Software behaviour:** 314 tests on synthetic data, locally and on CI.
  They check the pre-specified computations, not any empirical result.
- **Execution record:** each empirical analysis was run once; its result
  set carries a manifest of input and output hashes and passed its
  verification function when published.
- **Not done:** no independent reproduction of the empirical study, on
  another machine or from a fresh CRSP extraction, has been performed.

## Known limitations

- The CRSP vintage cannot be fixed by the repository (see Data).
- The original pre-specification synthetic-outcome experiments cannot be
  rerun exactly; their code was lost. A documented rerun replaces them
  (pre-analysis plan, "Reproducibility of the evidence").
- Rerunning an upstream stage does not remove `forecast_performance/`,
  `h1_robustness/` or `h4/`. The last two, like `inference/`, detect
  changed inputs through their verification functions;
  `forecast_performance/` has no manifest.
- `make_tables.py` does not call the verification functions; run the check
  above first. It is not tracked by Git while the paper is unreleased.
- Commands are written for Windows PowerShell; on other systems use
  `.venv/bin/python`.
