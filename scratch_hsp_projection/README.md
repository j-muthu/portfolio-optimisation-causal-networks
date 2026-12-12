# First-phase HSP rerun with HSP's published clustering step

Every first-phase configuration that goes through `hsp_weights_from_S` (V0,
V1 and V2 under DYNOTEARS and VARLiNGAM, the driver-count sweep, the
feedback-parameter grid and the 20-seed audit) is replayed with HSP's
published clustering step (Algorithm 1, eq. 48):

    D = distance_from_S(S)                 unchanged
    B = nearestPD(D)                       Higham (1988), nearest_pd.py
    linkage(B, "single") on the rows of B  i.e. hrp_weights on squareform(pdist(B))

Quasi-diagonalisation, recursive bisection and the covariance are unchanged.
Each configuration is also replayed with the committed clustering, which
reproduces every stored weight and Sharpe ratio exactly. Graphs and
sensitivities come from `cache/` read-only; nothing is written outside this
folder.

## Scripts

- `nearest_pd.py`: the Higham nearest positive-definite matrix.
- `replay_hsp.py --group <v0_w252|v0_w504|dyno_w252|dyno_w504|varl_w252|varl_w504>`:
  both clusterings for one group of configurations; writes `summary_<group>.csv`.
- `seed_audit.py --seeds ...`: the seed audit (FFNN cache off, networks retrained
  in memory); writes `seed_audit_<seeds>.csv`.
- `downstream.py`: the J4 contrasts, `robust_stats.py --phase-ii` and the seed
  figure for both clusterings (`results_<track>/`, `gen_<track>/`, `figures_<track>/`).
- `report.py`: collects the checks and tables into `report.json`, `report_*.csv`
  and `report.out`.

## Not committed

`runs/` (one bundle per configuration and clustering) and
`weights_all_configs.parquet` (every per-rebalance weight) are left out
because of their size; the scripts regenerate them.

## Regenerating results/ with the fixed pipeline

After both corrections went into the pipeline (`hsp.py`: published clustering
by default; `closed_loop.py`: simple-return compounding), every bundle was
regenerated with the repository's own launchers:

- `regenerate.py --workers 8` reruns all 212 cells (settings from the arXiv v1
  bundles, K = 17, discovery cache on), each through `run_cell.py`, which
  blocks network access and reads prices from the cache only. Its yfinance and
  curl guards were added after `scripts.regime_analysis` had once refetched
  ^VIX from Yahoo (the cached series stopped short of the requested span); the
  day counts in every VIX and NBER regime are identical to v1.
- `verify_regenerated.py` checks each new bundle: configurations match v1;
  weights match v1 (or the published-step replay for HSP cells); net values
  match the stored-weight simple-return recomputation. All 212 agree to
  floating-point noise except the four PCORR-HRP (D0pc) cells, which differ
  from v1 at a minority of rebalances (15 of 215 at 252 days; Sharpe within
  0.0004). `d0pc_check/replay_d0pc.py` shows this is
  not the projection, and the D0pc code at commit f7227d6 gives the
  regenerated weights too, so no committed code reproduces those v1 bundles.
- `verify_collated.py` checks the regenerated CSVs and macros against
  `../scratch_hsp_checks/logret/hsp_published/`: identical apart from D0pc.

The arXiv v1 bundles were backed up to `~/thesis-arxiv-v1-results/` (outside
the repository) before they were overwritten.
