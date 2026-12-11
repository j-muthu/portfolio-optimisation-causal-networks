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
