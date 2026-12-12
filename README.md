# Causal discovery for portfolio optimisation

Code for the paper "Portfolio Optimisation with Causal Networks", which grew
out of my MSc thesis. It fits causal graphs (DYNOTEARS, VARLiNGAM, ridge-Granger)
over S&P 100 daily returns plus macro drivers, turns each graph into portfolio
weights, and backtests monthly rebalances from 2007 to 2024.

The paper is in `paper/`, which is the only copy of its source. The scripts
write its figures (`paper/figures/`) and macros (`paper/_generated/`) there
directly, `reproduction.py` compiles it, and `scripts/build_arxiv_package.sh`
builds the arXiv upload from it (see "Building the arXiv package" below).

The MSc thesis as submitted (`msc26jm/`, with its PDF), its presentation
slides (`Thesis_Presentation/`) and the presentation Q&A notes
(`PRESENTATION_QA.md`) are on the `thesis` branch, not on `main`. The thesis
reports the same analyses as the paper, with the first version's numbers.

Everything in the report is reproduced by `reproduction.py`. It runs the
launchers in `scripts/` as subprocesses from the repository root, in order,
and stops at the first failure. Backtest cells whose
`results/<tag>/closed_loop.pkl` bundle already exists are skipped, so the run
is idempotent and can be restarted after a failure. Child output goes to
`results/reproduction_logs/<name>.log`.

## 1. Set up

Python 3.13 is required. The vendored `causalnex/`, `lingam/` and
`nts-notears/` trees are pruned copies (only the modules the pipeline
imports, plus their licences) and are imported directly, so do not
pip-install them.

```bash
python3.13 -m venv .venv
.venv/bin/pip install -r pipeline/requirements.txt
```

## 2. Get the data

Everything reads from `cache/`, which is not tracked in git. The first run
fills it. Asset prices come from CRSP through WRDS and need a WRDS line in
`~/.pgpass` (see `pipeline/data/wrds_backend.py`); without it the code falls
back to Yahoo Finance, which lacks delisted tickers and adjusts prices
differently, so it will not reproduce the reported numbers. Macro drivers
(FRED, Yahoo) and the S&P 500 membership history download automatically and
need no key. The asset universe is frozen in `scripts/phase_i_universe.txt`
(99 tickers); do not edit it, because every result depends on the same column
set.

Once `cache/` is populated nothing makes a network call, and graph fits are
served from `cache/discovery/` keyed on the exact window bytes. A backtest
cell then takes about a minute instead of hours.

## 3. Run it

```bash
.venv/bin/python reproduction.py
```

A cold run fits every discovery graph from scratch and takes hours per
(method, window) pair. Useful flags:

```bash
python reproduction.py --list                 # the steps
python reproduction.py --only phase2 --dry-run
python reproduction.py --from collate         # start part-way through
python reproduction.py --skip checks
python reproduction.py --force                # re-run cells that already have a bundle
python reproduction.py --k 17                 # override the calibrated K (the report uses 17)
```

The steps, in order:

| Step | What it does |
| --- | --- |
| `preflight` | Python version, vendored trees, WRDS credential |
| `tests` | the unit-test suite (88 tests, under a minute) |
| `phase1` | Phase I variants V0, V0', V1, V2 at 252 and 504 days; V1 calibrates K first |
| `phase1_sweeps` | J4a K sweep, J4b alpha/gamma grid, `collate_j4` |
| `phase2` | the graph-to-allocator ablation grid (DYNOTEARS, VARLiNGAM, Granger) |
| `phase2_sweeps` | sparsity-threshold and transaction-cost sweeps |
| `gates` | cache-hit gate, DAG diagnostics, and the D0/V0' replication gate |
| `checks` | directional prior, FFNN seed audit, NTS-NOTEARS probe |
| `collate` | Phase II matrix and contrasts, regimes, robust statistics |
| `figures` | the Phase II figures |
| `oos` | the 2025-26 out-of-sample slice (Yahoo prices, separate caches) |
| `compile` | `latexmk -pdf main.tex` in `paper/` (skipped if latexmk is absent) |

Outputs land in `results/` (CSVs), `paper/figures/` (the figures) and
`paper/_generated/` (LaTeX macros that `paper/main.tex` inputs).

## Notes on reproducibility

- DYNOTEARS and VARLiNGAM fits are deterministic. The same window produces a
  bit-identical graph across processes and machines.
- The Phase I V1/V2 path trains a small PyTorch network for sensitivities at a
  fixed seed. Refits on Apple Silicon (MPS) at the same seed reproduce the
  cached sensitivities exactly; the seed audit in the `checks` step quantifies
  the spread across seeds.
- The `results/*/closed_loop.pkl` bundles are gitignored because of size. Only
  the CSVs, figures and generated macros are tracked.

### The distance-projection correction (2026-09-05)

Until 2026-09-05 every HRP and HERC allocator nearest-PSD projected its
clustering distance matrix before linkage (inherited from the Phase I code).
A Euclidean distance matrix has one positive eigenvalue, so the projection
collapsed the distance to rank one and single linkage degenerated to a chain.
The projection is now off by default and kept behind
`psd_project_distance=True` in `pipeline/portfolio/directed.py` and
`causal_hsp.py` so the original Phase I bundle can still be replayed. All
affected cells, batteries and figures were re-run. The report's Appendix
records what changed.

### The revision after arXiv v1 (December 2026)

Two corrections, and every bundle in `results/` was regenerated with them:

- First-phase HSP now uses HSP's published clustering step (Algorithm 1,
  eq. 48): `B = nearestPD(D)` (Higham 1988), then single linkage on the rows
  of `B`. `hsp_weights_from_S(..., clustering="condensed")` keeps the arXiv v1
  behaviour.
- The backtest compounds simple returns. `shakedown.py` builds daily log
  returns, and up to arXiv v1 the backtest compounded them as if they were
  simple returns; `closed_loop.prices_from_log_returns` now converts them
  with `exp(r) - 1` first.

The arXiv v1 code and results are on the branch `arxiv-v1`. The checks
behind both corrections are in `scratch_hsp_checks/` and
`scratch_hsp_projection/`.

The paper in `paper/` reports the corrected results, and its Section 5.6
says what changed. The numbers it quotes that no committed CSV holds (the
SPA rerun without STRUCT-RP, the cost sweep, the ridge-Granger SEMCOV-HRP
contrast and STRUCT-RP against CORR-HRP) come from
`scratch_hsp_checks/paper_update/paper_numbers.py`. The thesis, on the
`thesis` branch, keeps its original text and numbers.

## Building the arXiv package

Compile the paper, then build the package:

```bash
cd paper && latexmk -pdf main.tex && cd ..
scripts/build_arxiv_package.sh
```

This writes `build/arxiv_upload.tar.gz` (`main.tex`, `references.bib`,
`figures/`, `_generated/`) and `build/preview.pdf`. Upload the tarball only.
`build/` is gitignored, as is `private/`, which holds the submission notes,
the uploaded packages and other material that is not published.

## Licence

The code is released under the MIT licence (see `LICENSE`). The licence does
not cover:

- the paper in `paper/`, which is released under the Creative Commons
  Attribution 4.0 licence (CC BY 4.0,
  https://creativecommons.org/licenses/by/4.0/), the same licence as its
  arXiv version;
- the thesis report in `msc26jm/` on the `thesis` branch, which is copyright
  Joshua Muthu, all rights reserved;
- the vendored `causalnex/`, `lingam/` and `nts-notears/` trees, which keep
  their own licences (see the licence file in each);
- the slides in `Thesis_Presentation/` on the `thesis` branch, which are
  copyright Joshua Muthu, all rights reserved.

The slides use Imperial College London's Beamer template, which is not
included here because its licence restricts it to Imperial staff and
students. To compile `Thesis_Presentation/presentation.tex` (on the `thesis`
branch), copy the theme
files, `Fonts/` and `Images/` from
https://github.com/ImperialCollegeLondon/imperial_latex_templates into
`Thesis_Presentation/`.
