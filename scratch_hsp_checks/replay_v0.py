"""Replay Phase I V0 (vanilla HSP, K=17) from cached data and cached FFNN
sensitivities under several clustering modes (all share the same S, the same
covariance and the same quasi-diagonalisation and bisection code):

  current        D = Euclidean distance between rows of S; linkage on the
                 condensed D (hrp.py:88-93). This is what the pipeline runs.
  projection_on  as current, but D -> nearest_psd(D) first (hsp.py:75-78).
  published      B = nearest_psd(D); linkage(B, "single") with B passed as a
                 square matrix, so scipy treats its rows as observations and
                 re-distances them with the Euclidean metric (HSP Alg. 1, eq. 48).
  rows_noproj    linkage(D, "single") with D passed as observations.

The first version of this script (two modes only) is kept as
replay_v0_twomode_original.py; its outputs are replay_summary_w*.json.

Guards (no pipeline code is edited):
  * every socket connect raises, so no WRDS / Yahoo / FRED / GitHub call can run;
  * FFNN training is replaced by a function that raises, so a cache miss
    cannot train a network or write anything under cache/ffnn/;
  * all run outputs go to scratch_hsp_checks/runs/ (never results/).

Usage: python scratch_hsp_checks/replay_v0.py --window 252 [--modes current,projection_on,published,rows_noproj]
"""
from __future__ import annotations

import argparse
import json
import logging
import pickle
import socket
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
SCRATCH = ROOT / "scratch_hsp_checks"
sys.path.insert(0, str(ROOT))


# ---- network guard -------------------------------------------------------
def _blocked(*a, **k):
    raise RuntimeError("NETWORK BLOCKED by scratch_hsp_checks guard")


socket.socket.connect = _blocked          # type: ignore[assignment]
socket.socket.connect_ex = _blocked       # type: ignore[assignment]
socket.create_connection = _blocked       # type: ignore[assignment]

import pipeline.closed_loop as cl_mod                       # noqa: E402
import pipeline.sensitivities.ffnn as ffnn                  # noqa: E402
from pipeline.evaluation.metrics import annualised_sharpe   # noqa: E402
from pipeline.portfolio.hsp import hsp_weights_from_S       # noqa: E402
from pipeline.portfolio.hsp import sample_covariance        # noqa: E402
from pipeline.portfolio._old_v123 import nearest_psd        # noqa: E402
from pipeline.portfolio.hrp import quasi_diagonal_order, recursive_bisection  # noqa: E402
from pipeline.sensitivities.sensitivity_matrix import distance_from_S  # noqa: E402
from pipeline.data.drivers import DRIVER_CATALOGUE          # noqa: E402
from pipeline.shakedown import run_shakedown                # noqa: E402
import scripts.run_phase_i as rpi                           # noqa: E402


# ---- FFNN guard: cache reads only ----------------------------------------
class CacheMiss(RuntimeError):
    pass


def _no_training(*a, **k):
    raise CacheMiss("FFNN cache miss: training is disabled in this replay")


ffnn._train_one_arch = _no_training

SENS_LOG: dict[pd.Timestamp, dict] = {}
_orig_fit = ffnn.fit_sensitivities_window


def _logged_fit(*a, **k):
    sw = _orig_fit(*a, **k)
    SENS_LOG[pd.Timestamp(sw.rebalance_date)] = {
        "cache_key": sw.metadata.get("cache_key"),
        "cache_hit": sw.metadata.get("cache_hit"),
        "arch": sw.arch, "val_rmse": sw.val_rmse,
        "n_train": sw.n_train, "n_val": sw.n_val,
    }
    return sw


import pipeline.stage1_pipeline as s1_mod  # noqa: E402
s1_mod.fit_sensitivities_window = _logged_fit

# ---- memoise stage 1 so the ON run reuses the OFF run's S ---------------
STAGE1: dict[pd.Timestamp, object] = {}
_orig_stage1 = cl_mod.fit_stage1_rebalance


def _memo_stage1(*a, **k):
    t = pd.Timestamp(k["rebalance_date"])
    if t not in STAGE1:
        STAGE1[t] = _orig_stage1(*a, **k)
    return STAGE1[t]


cl_mod.fit_stage1_rebalance = _memo_stage1

# ---- the V0 allocation hook ---------------------------------------------
import warnings                                              # noqa: E402
from scipy.cluster.hierarchy import ClusterWarning           # noqa: E402
from scipy.cluster.hierarchy import linkage as scipy_linkage  # noqa: E402
from scipy.spatial.distance import pdist                     # noqa: E402

ALL_MODES = ("current", "projection_on", "published", "rows_noproj")
MODE = {"mode": "current"}
STASH: dict[pd.Timestamp, dict] = {}
DIAG = {"cluster_warnings": {m: 0 for m in ALL_MODES}}


def _weights_obs(S, asset_names, returns_window, mode, linkage_method):
    """HSP weights with linkage on a square matrix treated as observations."""
    returns = returns_window[asset_names].dropna()
    D = distance_from_S(S, asset_names)
    cov = sample_covariance(returns).loc[D.index, D.columns]
    X = nearest_psd(D.to_numpy()) if mode == "published" else D.to_numpy()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ClusterWarning)
        tree = scipy_linkage(X, method=linkage_method)
    DIAG["cluster_warnings"][mode] += sum(
        issubclass(c.category, ClusterWarning) for c in caught)
    order = quasi_diagonal_order(tree, n_items=len(D))
    w = recursive_bisection(cov.to_numpy(), order)
    w = w / w.sum()
    extra = {"tree": tree, "X": X}
    return pd.Series(w, index=list(D.index), name="weight"), extra


def _v0_modes(S, asset_names, returns_window, linkage_method="single"):
    out, extra = {}, {}
    out["current"] = hsp_weights_from_S(S, asset_names, returns_window,
                                        linkage_method=linkage_method,
                                        psd_project_distance=False)
    out["projection_on"] = hsp_weights_from_S(S, asset_names, returns_window,
                                              linkage_method=linkage_method,
                                              psd_project_distance=True)
    for m in ("published", "rows_noproj"):
        out[m], extra[m] = _weights_obs(S, asset_names, returns_window, m,
                                        linkage_method)
    t = pd.Timestamp(returns_window.index[-1])
    if t not in STASH:
        # Checks, once per date: (a) scipy's 2-D path equals linkage on
        # pdist(rows, "euclidean"); (b) rank of nearest_psd(D), counting
        # eigenvalues above 1e-6 of the largest (S and D are float32).
        chk = {}
        for m in ("published", "rows_noproj"):
            X = extra[m]["X"]
            t2 = scipy_linkage(pdist(X, "euclidean"), method=linkage_method)
            chk[f"{m}_tree_equals_pdist_tree"] = bool(
                np.array_equal(extra[m]["tree"], t2))
        ev = np.linalg.eigvalsh(extra["published"]["X"])
        chk["rank_nearest_psd_D"] = int((ev > 1e-6 * max(ev.max(), 1e-300)).sum())
        D = distance_from_S(S, asset_names).to_numpy()
        evD = np.linalg.eigvalsh((D + D.T) / 2)
        chk["n_positive_eig_D"] = int((evD > 1e-6 * np.abs(evD).max()).sum())
        STASH[t] = {"assets": list(asset_names), "weights": out, "checks": chk}
    return out[MODE["mode"]]


cl_mod.v2_causal_hsp_closed_loop = _v0_modes


def run(window: int, mode: str):
    MODE["mode"] = mode
    tag = f"v0_w{window}_{mode}"
    out = SCRATCH / "runs" / tag
    driver_specs = [s for s in DRIVER_CATALOGUE if s.name not in rpi.DROP_DRIVERS]
    universe = rpi.UNIVERSE_FILE.read_text().strip().split(",")
    t0 = time.time()
    res = run_shakedown(
        start=rpi.DATA_START, end=rpi.DATA_END, backtest_start=rpi.BACKTEST_START,
        universe_override=universe, driver_specs=driver_specs,
        K_default=17, use_k_calibration=False,
        k_calibration_B=50, k_calibration_n_jobs=-1, k_calibration_permuted_max_iter=20,
        window_size=window, lookback_days=window, holding_days=21, rebalance_step_days=21,
        transaction_cost_bps=5.0, alpha=0.6, gamma_ema=0.3,
        selection_method="correlation", discovery_method="dynotears",
        discovery_kwargs=None, tag=f"phase_i_v0_w{window}",
        output_dir=out, use_cache=True, discovery_cache=False,
    )
    return res, time.time() - t0


def sharpe_of(bt):
    r = bt.nav_net.pct_change().dropna()
    return annualised_sharpe(r)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--window", type=int, required=True)
    p.add_argument("--modes", default=",".join(ALL_MODES))
    args = p.parse_args()
    w = args.window
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    assert set(modes) <= set(ALL_MODES), modes
    logging.basicConfig(level=logging.WARNING)

    with (ROOT / "results" / f"phase_i_v0_w{w}" / "closed_loop.pkl").open("rb") as fh:
        stored = pickle.load(fh)["backtest"]
    stored_w = {pd.Timestamp(r.rebalance_date): r.weights for r in stored.rebalances}

    results, runtimes = {}, {}
    for m in modes:          # stage 1 runs once (first mode); later modes reuse it
        res, dt = run(w, m)
        results[m], runtimes[m] = res.closed_loop.backtest, dt
        print(f"mode={m} sharpe={sharpe_of(results[m]):.6f} runtime={dt:.1f}s", flush=True)

    rows = []
    base = results[modes[0]].rebalances
    for i, rec0 in enumerate(base):
        t = pd.Timestamp(rec0.rebalance_date)
        ws = stored_w[t]
        idx = ws.index
        row = {"date": t.date(), "hsp_ran": t in STASH, "n_assets": len(idx)}
        for m in modes:
            rec = results[m].rebalances[i]
            assert pd.Timestamp(rec.rebalance_date) == t
            row[f"maxabs_{m}_vs_stored"] = float((rec.weights.reindex(idx) - ws).abs().max())
        rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(SCRATCH / f"weights_modes_w{w}.csv", index=False)

    checks = pd.DataFrame({t: v["checks"] for t, v in STASH.items()}).T
    hsp = df[df.hsp_ran]
    summary = {
        "window": w,
        "modes": modes,
        "n_rebalances": len(df),
        "n_rebalances_with_hsp": int(df.hsp_ran.sum()),
        "n_ffnn_cache_hits": int(sum(1 for v in SENS_LOG.values() if v["cache_hit"])),
        "n_ffnn_calls": len(SENS_LOG),
        "sharpe_stored_bundle": sharpe_of(stored),
        "sharpe": {m: sharpe_of(results[m]) for m in modes},
        "max_abs_weight_diff_vs_stored": {
            m: float(df[f"maxabs_{m}_vs_stored"].max()) for m in modes},
        "median_over_hsp_dates_maxabs_vs_stored": {
            m: float(hsp[f"maxabs_{m}_vs_stored"].median()) for m in modes},
        "n_hsp_dates_differ_from_stored_gt_1e-12": {
            m: int((hsp[f"maxabs_{m}_vs_stored"] > 1e-12).sum()) for m in modes},
        "checks": {
            "published_tree_equals_pdist_tree_all_dates":
                bool(checks["published_tree_equals_pdist_tree"].all()),
            "rows_noproj_tree_equals_pdist_tree_all_dates":
                bool(checks["rows_noproj_tree_equals_pdist_tree"].all()),
            "rank_nearest_psd_D_counts":
                checks["rank_nearest_psd_D"].value_counts().to_dict(),
            "n_positive_eig_D_counts":
                checks["n_positive_eig_D"].value_counts().to_dict(),
            "cluster_warnings_per_mode_all_runs": DIAG["cluster_warnings"],
        },
        "runtime_s": runtimes,
    }
    (SCRATCH / f"replay_modes_summary_w{w}.json").write_text(
        json.dumps(summary, indent=2, default=str))
    pd.DataFrame.from_dict(SENS_LOG, orient="index").to_csv(
        SCRATCH / f"ffnn_cache_keys_modes_w{w}.csv")
    with (SCRATCH / f"modes_stash_w{w}.pkl").open("wb") as fh:
        pickle.dump({"stash": STASH, "sens_log": SENS_LOG,
                     "selected": {t: s.selection.selected for t, s in STAGE1.items()}}, fh)
    print(json.dumps(summary, indent=2, default=str))


if __name__ == "__main__":
    main()
