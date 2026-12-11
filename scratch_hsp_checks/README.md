# Checks on the first-phase HSP code and on return compounding

These scripts audit two things for the revision after arXiv v1: how the
first-phase HSP re-implementation clusters, and how the backtest compounds
returns. They only read `results/` and `cache/`; every output is written here.

## HSP clustering and reproducibility

- `replay_v0.py` replays standard HSP (V0) from the cached sensitivities under
  four clustering modes: as committed (condensed distance, no projection),
  with the nearest-PSD projection, HSP's published step (nearest PSD, then
  linkage on the rows) and linkage on the rows without projection. Outputs:
  `replay_modes_summary_w*.json`, `weights_modes_w*.csv`. The first two-mode
  version is kept as `replay_v0_twomode_original.py` (outputs
  `replay_summary_w*.json`, `weights_compare_w*.csv`).
- `refit_v0.py`, `seed_device_check.py` and `cache_audit.py` check which device
  produced the committed sensitivities, whether refits are bit-reproducible on
  CPU and MPS, and what the FFNN cache holds.
- `inspect_bundles.py` prints what the stored bundles contain.

## Log returns compounded as simple returns

`shakedown.py` makes daily log returns, and `closed_loop.py` builds backtest
prices as `cumprod(1 + r)`, so the backtest treats log returns as simple ones.

- `logret_check.py` is the first single-cell check.
- `logret/` recomputes every bundle from its stored weights, turnover, holding
  periods and costs with `exp(r) - 1` (`build_corrected.py`), reruns the
  collation, robust-statistics and out-of-sample scripts on both tracks
  (`run_collations.py`), and compares them (`compare.py`, `tables.py`). Main
  outputs: `per_bundle_sharpe.csv`, `contrasts_current_vs_corrected.csv`,
  `macros_current_vs_corrected.csv` and `statements.csv` (each claim in the
  abstract and Section 5, tested on both tracks).
- `logret/hsp_published/` repeats this with the first-phase weights from
  `../scratch_hsp_projection/` (HSP's published clustering step).

## Not committed

Pickled backtests, parquet files, the symlinks into `results/` and logs over
1 MB are left out because of their size; the scripts regenerate them. Some
scripts read the arXiv source from
`~/arxiv/portfolio-optimisation-causal-networks/submission`.
