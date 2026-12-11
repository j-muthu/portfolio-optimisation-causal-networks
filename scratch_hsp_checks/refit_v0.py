"""B2 extension: refit every Phase I V0 window from scratch (use_cache=False,
so nothing is read from or written to cache/ffnn/ for the fit) on a given
device at seed 0, then:
  * compare each fresh S with the cached S for that window (read-only), and
  * rerun the V0 backtest on the fresh S (projection off, as committed) and
    compare weights and net Sharpe with the stored bundle.

Network is blocked; outputs go to scratch_hsp_checks/runs/.
Usage: python scratch_hsp_checks/refit_v0.py --window 252 --device cpu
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


def _blocked(*a, **k):
    raise RuntimeError("NETWORK BLOCKED by scratch_hsp_checks guard")


socket.socket.connect = _blocked          # type: ignore[assignment]
socket.socket.connect_ex = _blocked       # type: ignore[assignment]
socket.create_connection = _blocked       # type: ignore[assignment]

import torch                                                # noqa: E402
import pipeline.sensitivities.ffnn as ffnn                  # noqa: E402
import pipeline.stage1_pipeline as s1_mod                   # noqa: E402
from pipeline.evaluation.metrics import annualised_sharpe   # noqa: E402
from pipeline.data.drivers import DRIVER_CATALOGUE          # noqa: E402
from pipeline.shakedown import run_shakedown                # noqa: E402
import scripts.run_phase_i as rpi                           # noqa: E402

DEVICE = {"dev": "cpu", "seed": 0}
LOG: dict[pd.Timestamp, dict] = {}
_orig_fit = ffnn.fit_sensitivities_window
_orig_train = ffnn._train_one_arch


class _Miss(Exception):
    pass


def _cached_S(kwargs):
    """Look up the cached S for these inputs with training disabled."""
    def _raise(*a, **k):
        raise _Miss()
    ffnn._train_one_arch = _raise
    try:
        sw = _orig_fit(**{**kwargs, "use_cache": True})
        return sw.metadata["cache_key"], sw.S, sw.arch
    except _Miss:
        return None, None, None
    finally:
        ffnn._train_one_arch = _orig_train


def _refit(**kwargs):
    kwargs = dict(kwargs)
    key, S_c, arch_c = _cached_S(kwargs)
    sw = _orig_fit(**{**kwargs, "use_cache": False, "device": DEVICE["dev"],
                      "seed": DEVICE["seed"]})
    t = pd.Timestamp(sw.rebalance_date)
    LOG[t] = {"cache_key": key, "cache_hit": S_c is not None,
              "arch_fresh": sw.arch, "arch_cached": arch_c,
              "max_abs_dS_vs_cache": (float(np.abs(sw.S - S_c).max())
                                      if S_c is not None else np.nan)}
    return sw


s1_mod.fit_sensitivities_window = _refit


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--window", type=int, required=True)
    p.add_argument("--device", default="cpu")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    DEVICE.update(dev=args.device, seed=args.seed)
    logging.basicConfig(level=logging.WARNING)
    w = args.window
    tag = f"refit_v0_w{w}_{args.device}_s{args.seed}"

    with (ROOT / "results" / f"phase_i_v0_w{w}" / "closed_loop.pkl").open("rb") as fh:
        stored = pickle.load(fh)["backtest"]
    stored_w = {pd.Timestamp(r.rebalance_date): r.weights for r in stored.rebalances}

    driver_specs = [s for s in DRIVER_CATALOGUE if s.name not in rpi.DROP_DRIVERS]
    universe = rpi.UNIVERSE_FILE.read_text().strip().split(",")
    t0 = time.time()
    res = run_shakedown(
        start=rpi.DATA_START, end=rpi.DATA_END, backtest_start=rpi.BACKTEST_START,
        universe_override=universe, driver_specs=driver_specs,
        K_default=17, use_k_calibration=False,
        window_size=w, lookback_days=w, holding_days=21, rebalance_step_days=21,
        transaction_cost_bps=5.0, alpha=0.6, gamma_ema=0.3,
        selection_method="correlation", discovery_method="dynotears",
        tag=f"phase_i_v0_w{w}", output_dir=SCRATCH / "runs" / tag,
        use_cache=True,
    )
    dt = time.time() - t0
    bt = res.closed_loop.backtest
    wdiff = []
    for rec in bt.rebalances:
        ws = stored_w[pd.Timestamp(rec.rebalance_date)]
        wdiff.append(float((rec.weights.reindex(ws.index) - ws).abs().max()))
    log = pd.DataFrame.from_dict(LOG, orient="index")
    log.to_csv(SCRATCH / f"{tag}_per_window.csv")
    summary = {
        "window": w, "device": args.device, "seed": args.seed,
        "torch": torch.__version__,
        "n_windows_refit": len(log),
        "n_windows_with_cache_entry": int(log.cache_hit.sum()),
        "n_windows_S_bit_identical_to_cache": int((log.max_abs_dS_vs_cache == 0).sum()),
        "max_abs_dS_vs_cache": float(log.max_abs_dS_vs_cache.max()),
        "n_windows_arch_differs_from_cache": int(
            sum(a != b for a, b in zip(log.arch_fresh, log.arch_cached))),
        "max_abs_weight_diff_vs_stored": float(max(wdiff)),
        "n_rebalances_weights_differ_gt_1e-12": int(sum(d > 1e-12 for d in wdiff)),
        "sharpe_stored": annualised_sharpe(stored.nav_net.pct_change().dropna()),
        "sharpe_refit": annualised_sharpe(bt.nav_net.pct_change().dropna()),
        "runtime_s": dt,
    }
    (SCRATCH / f"{tag}_summary.json").write_text(json.dumps(summary, indent=2, default=str))
    print(json.dumps(summary, indent=2, default=str))


if __name__ == "__main__":
    main()
