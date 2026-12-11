"""Replay Phase I V0 (vanilla HSP, K=17) from cached data and cached FFNN
sensitivities, with the nearest-PSD distance projection OFF and ON.

Guards (no pipeline code is edited):
  * every socket connect raises, so no WRDS / Yahoo / FRED / GitHub call can run;
  * FFNN training is replaced by a function that raises, so a cache miss
    cannot train a network or write anything under cache/ffnn/;
  * all run outputs go to scratch_hsp_checks/runs/ (never results/).

Usage: python scratch_hsp_checks/replay_v0.py --window 252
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
MODE = {"psd": False}
STASH: dict[pd.Timestamp, dict] = {}


def _v0_both(S, asset_names, returns_window, linkage_method="single"):
    w_off = hsp_weights_from_S(S, asset_names, returns_window,
                               linkage_method=linkage_method, psd_project_distance=False)
    w_on = hsp_weights_from_S(S, asset_names, returns_window,
                              linkage_method=linkage_method, psd_project_distance=True)
    t = pd.Timestamp(returns_window.index[-1])
    STASH[t] = {"S": S.copy(), "assets": list(asset_names), "w_off": w_off, "w_on": w_on}
    return w_on if MODE["psd"] else w_off


cl_mod.v2_causal_hsp_closed_loop = _v0_both


def run(window: int, psd: bool):
    MODE["psd"] = psd
    tag = f"v0_w{window}_psd{'on' if psd else 'off'}"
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
    args = p.parse_args()
    w = args.window
    logging.basicConfig(level=logging.WARNING)

    with (ROOT / "results" / f"phase_i_v0_w{w}" / "closed_loop.pkl").open("rb") as fh:
        stored = pickle.load(fh)["backtest"]
    stored_w = {pd.Timestamp(r.rebalance_date): r.weights for r in stored.rebalances}

    res_off, dt_off = run(w, psd=False)
    res_on, dt_on = run(w, psd=True)

    rows = []
    for rec_off, rec_on in zip(res_off.closed_loop.backtest.rebalances,
                               res_on.closed_loop.backtest.rebalances):
        t = pd.Timestamp(rec_off.rebalance_date)
        ws = stored_w[t]
        idx = ws.index
        assert list(rec_off.weights.index) == list(idx), t
        d_off = float((rec_off.weights.reindex(idx) - ws).abs().max())
        d_on = float((rec_on.weights.reindex(idx) - ws).abs().max())
        d_onoff = float((rec_on.weights.reindex(idx) - rec_off.weights.reindex(idx)).abs().max())
        rows.append({"date": t.date(), "hsp_ran": t in STASH, "n_assets": len(idx),
                     "maxabs_off_vs_stored": d_off, "maxabs_on_vs_stored": d_on,
                     "maxabs_on_vs_off": d_onoff})
    df = pd.DataFrame(rows)
    df.to_csv(SCRATCH / f"weights_compare_w{w}.csv", index=False)

    hsp = df[df.hsp_ran]
    summary = {
        "window": w,
        "n_rebalances": len(df),
        "n_rebalances_with_hsp": int(df.hsp_ran.sum()),
        "n_ffnn_cache_hits": int(sum(1 for v in SENS_LOG.values() if v["cache_hit"])),
        "n_ffnn_calls": len(SENS_LOG),
        "max_abs_weight_diff_OFF_vs_stored": float(df.maxabs_off_vs_stored.max()),
        "max_abs_weight_diff_ON_vs_stored": float(df.maxabs_on_vs_stored.max()),
        "median_over_dates_ON_vs_stored": float(hsp.maxabs_on_vs_stored.median()),
        "n_dates_ON_differs_gt_1e-12": int((hsp.maxabs_on_vs_stored > 1e-12).sum()),
        "n_dates_OFF_differs_gt_1e-12": int((hsp.maxabs_off_vs_stored > 1e-12).sum()),
        "sharpe_stored_bundle": sharpe_of(stored),
        "sharpe_replay_OFF": sharpe_of(res_off.closed_loop.backtest),
        "sharpe_replay_ON": sharpe_of(res_on.closed_loop.backtest),
        "runtime_s_off": dt_off, "runtime_s_on": dt_on,
    }
    (SCRATCH / f"replay_summary_w{w}.json").write_text(json.dumps(summary, indent=2, default=str))
    pd.DataFrame.from_dict(SENS_LOG, orient="index").to_csv(SCRATCH / f"ffnn_cache_keys_w{w}.csv")
    with (SCRATCH / f"stage1_stash_w{w}.pkl").open("wb") as fh:
        pickle.dump({"stash": STASH, "sens_log": SENS_LOG,
                     "selected": {t: s.selection.selected for t, s in STAGE1.items()}}, fh)
    print(json.dumps(summary, indent=2, default=str))


if __name__ == "__main__":
    main()
