"""Replay every first-phase HSP configuration with (a) the clustering as
committed and (b) HSP's published clustering step (Algorithm 1, eq. 48):

    D = distance_from_S(S)                       (unchanged)
    B = nearestPD(D)                             (Higham 1988; nearest_pd.py)
    linkage(B, "single") with B's rows as observations, i.e. hrp_weights on
    squareform(pdist(B))                         (quasi-diagonalisation and
                                                  bisection unchanged)

Everything else is the pipeline's own code, called through run_shakedown with
each bundle's stored configuration, so the closed-loop feedback stays live
(a change in weights changes the reward, the utility and, potentially, the
next selection).

Reuse without recomputation, all read-only:
  * DYNOTEARS / VARLiNGAM graphs from cache/discovery (a miss raises);
  * FFNN sensitivities from cache/ffnn (a miss trains in memory on the
    default device, seed 0, and is never written);
  * prices and drivers from cache/ (fetches and cache writes raise).
In-process memoisation (content-keyed) makes the second and later runs in a
group cheap.

Usage: python scratch_hsp_projection/replay_hsp.py --group v0_w252
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import pickle
import socket
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent
CACHE = (ROOT / "cache").resolve()
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(OUT))


# ---- guards ------------------------------------------------------------------
def _blocked(*a, **k):
    raise RuntimeError("NETWORK BLOCKED by scratch_hsp_projection guard")


socket.socket.connect = _blocked          # type: ignore[assignment]
socket.socket.connect_ex = _blocked       # type: ignore[assignment]
socket.create_connection = _blocked       # type: ignore[assignment]


def _under_cache(path) -> bool:
    try:
        return CACHE in Path(path).resolve().parents or Path(path).resolve() == CACHE
    except Exception:
        return False


_df_to_parquet = pd.DataFrame.to_parquet


def _guarded_to_parquet(self, path, *a, **k):
    if _under_cache(path):
        raise RuntimeError(f"write under cache/ blocked: {path}")
    return _df_to_parquet(self, path, *a, **k)


pd.DataFrame.to_parquet = _guarded_to_parquet    # type: ignore[assignment]

import torch                                                          # noqa: E402

_torch_save = torch.save


def _guarded_torch_save(obj, f, *a, **k):
    if isinstance(f, (str, Path)) and _under_cache(f):
        raise RuntimeError(f"torch.save under cache/ blocked: {f}")
    return _torch_save(obj, f, *a, **k)


torch.save = _guarded_torch_save

from pipeline.data import assets                                      # noqa: E402


def _no(*a, **k):
    raise RuntimeError("price fetch / cache write blocked")


assets._write_cache = _no
assets.fetch_from_wrds = _no
assets.fetch_from_yfinance = _no


def _fetch_one_offline(ticker, start, end, use_cache=True, prefer=("wrds", "yfinance")):
    """Cache-only stand-in for assets.fetch_one (assets.py:168-196). For the
    six tickers listed after `start`, the real function returns the same
    cached series sliced to [start, end] (via cache/wrds) and rewrites the
    file; this returns the slice and writes nothing."""
    ticker = assets._normalise_ticker(ticker)
    cached = assets._read_cache(ticker)
    if cached is None:
        raise RuntimeError(f"no cached prices for {ticker}")
    series, src = cached
    return series.loc[start:end], src


assets.fetch_one = _fetch_one_offline

import pipeline.closed_loop as cl_mod                                  # noqa: E402
import pipeline.stage1_pipeline as s1_mod                              # noqa: E402
import pipeline.sensitivities.ffnn as ffnn                             # noqa: E402
import pipeline.factor_selection.correlation_selector as cs_mod        # noqa: E402
import pipeline.factor_selection.selector as sel_mod                   # noqa: E402
from pipeline.discovery.cache import CACHE_DIR as DISC_DIR, discovery_cache_key  # noqa: E402
from pipeline.data.drivers import DRIVER_CATALOGUE                     # noqa: E402
from pipeline.evaluation.metrics import annualised_sharpe              # noqa: E402
from pipeline.portfolio._old_v123 import nearest_psd                   # noqa: E402
from pipeline.portfolio.hrp import hrp_weights                         # noqa: E402
from pipeline.portfolio.hsp import sample_covariance                   # noqa: E402
from pipeline.sensitivities.sensitivity_matrix import distance_from_S  # noqa: E402
from pipeline.shakedown import run_shakedown                           # noqa: E402
from scipy.spatial.distance import pdist, squareform                   # noqa: E402
import scripts.run_phase_i as rpi                                      # noqa: E402
from nearest_pd import nearest_pd                                      # noqa: E402

RESULTS = ROOT / "results"
STATS = {"disc_hits": 0, "disc_miss": 0, "ffnn_cache": 0, "ffnn_memo": 0,
         "ffnn_trained": 0, "corr_memo": 0}


def _h(*frames) -> str:
    h = hashlib.sha1()
    for f in frames:
        if f is None:
            h.update(b"none")
            continue
        h.update(repr(tuple(f.shape)).encode())
        h.update(repr(list(f.columns)).encode())
        h.update(f.index.asi8.tobytes() if isinstance(f.index, pd.DatetimeIndex) else b"")
        h.update(np.ascontiguousarray(f.to_numpy(dtype=float)).tobytes())
    return h.hexdigest()


# ---- discovery: read-only cache, memoised ------------------------------------
_DISC: dict[str, object] = {}


def _disc_readonly(compute_fn, *, joint_window, driver_columns, asset_columns, method,
                   discovery_kwargs, use_cache):
    key = discovery_cache_key(joint_window, driver_columns, asset_columns, method,
                              discovery_kwargs)
    if key in _DISC:
        return _DISC[key]
    path = DISC_DIR / f"{key}.pkl"
    if not path.exists():
        STATS["disc_miss"] += 1
        raise RuntimeError(f"discovery cache miss {method} {joint_window.index[-1].date()} "
                           f"(would need a refit)")
    with path.open("rb") as fh:
        obj = pickle.load(fh)
    STATS["disc_hits"] += 1
    _DISC[key] = obj
    return obj


s1_mod.load_or_compute_discovery = _disc_readonly

# ---- correlation scores (V0 selector), memoised by content -------------------
_orig_ccs = cs_mod.cumulative_correlation_score
_CCS: dict[str, pd.Series] = {}


def _ccs_memo(driver_window, asset_window, lags=(0, 1)):
    key = _h(driver_window, asset_window) + repr(tuple(lags))
    if key not in _CCS:
        _CCS[key] = _orig_ccs(driver_window, asset_window, lags=lags)
    else:
        STATS["corr_memo"] += 1
    return _CCS[key].copy()


cs_mod.cumulative_correlation_score = _ccs_memo

# ---- stage A (causal scores), memoised per graph object ----------------------
_orig_stage_a = sel_mod.stage_a_score
_SA: dict = {}


def _stage_a_memo(discovery_window, *a, **k):
    key = (id(discovery_window), repr(a), repr(sorted(k.items())))
    if key not in _SA:
        _SA[key] = _orig_stage_a(discovery_window, *a, **k)
    return _SA[key]


sel_mod.stage_a_score = _stage_a_memo

# ---- FFNN: cache read, memo, or in-memory training (never written) -----------
_orig_fit = ffnn.fit_sensitivities_window
_orig_train = ffnn._train_one_arch
_FF: dict[str, object] = {}
FF_LOG: list[dict] = []


class _Miss(Exception):
    pass


def _fit_memo(*, drivers, assets, selected_drivers, rebalance_date, **kw):
    seed = kw.get("seed", 0)
    use_cache = kw.get("use_cache", True)
    elig = kw.get("asset_eligibility")
    key = "|".join([str(pd.Timestamp(rebalance_date).date()), ",".join(selected_drivers),
                    str(seed), str(use_cache),
                    _h(drivers[selected_drivers], assets, elig)])
    if key in _FF:
        STATS["ffnn_memo"] += 1
        return _FF[key]
    sw = None
    if use_cache:
        def _raise(*a, **k):
            raise _Miss()
        ffnn._train_one_arch = _raise
        try:
            sw = _orig_fit(drivers=drivers, assets=assets, selected_drivers=selected_drivers,
                           rebalance_date=rebalance_date, **kw)
            STATS["ffnn_cache"] += 1
        except _Miss:
            sw = None
        finally:
            ffnn._train_one_arch = _orig_train
    if sw is None:
        kw2 = dict(kw)
        kw2["use_cache"] = False
        sw = _orig_fit(drivers=drivers, assets=assets, selected_drivers=selected_drivers,
                       rebalance_date=rebalance_date, **kw2)
        STATS["ffnn_trained"] += 1
        FF_LOG.append({"date": str(pd.Timestamp(rebalance_date).date()),
                       "selected": list(selected_drivers), "seed": seed,
                       "reason": "cache off" if not use_cache else "cache miss"})
    _FF[key] = sw
    return sw


s1_mod.fit_sensitivities_window = _fit_memo

# ---- the HSP allocation hook -------------------------------------------------
_orig_v2 = cl_mod.v2_causal_hsp_closed_loop
MODE = {"mode": "off"}
CHECK: list[dict] = []


def _published(S, asset_names, returns_window, linkage_method="single", B_fn=nearest_pd):
    """hsp.py:70-83 with D replaced by the Euclidean distance between rows of
    B = nearestPD(D)."""
    returns = returns_window[asset_names].dropna()
    D = distance_from_S(S, asset_names)
    B = B_fn(D.to_numpy())
    Drows = pd.DataFrame(squareform(pdist(B, metric="euclidean")),
                         index=D.index, columns=D.columns)
    cov = sample_covariance(returns).loc[D.index, D.columns]
    return hrp_weights(Drows, cov, linkage_method=linkage_method), D, B


def _hook(S, asset_names, returns_window, linkage_method="single"):
    if MODE["mode"] == "off":
        return _orig_v2(S, asset_names, returns_window, linkage_method=linkage_method)
    w, D, B = _published(S, asset_names, returns_window, linkage_method)
    # Check: nearest_psd (eigenvalue clipping) in place of nearestPD.
    w_psd, _, B_psd = _published(S, asset_names, returns_window, linkage_method,
                                 B_fn=nearest_psd)
    _, iters = nearest_pd(D.to_numpy(), return_iters=True)
    B64 = nearest_pd(D.to_numpy().astype(np.float64))
    CHECK.append({
        "date": str(pd.Timestamp(returns_window.index[-1]).date()),
        "n_assets": len(asset_names), "D_dtype": str(D.to_numpy().dtype),
        "max_abs_B_nearestPD_minus_nearest_psd": float(np.abs(B - B_psd).max()),
        "max_abs_B_float64": float(np.abs(B64 - nearest_psd(D.to_numpy().astype(np.float64))).max()),
        "nearestPD_iterations": int(iters),
        "max_abs_w_nearestPD_minus_nearest_psd": float((w - w_psd.reindex(w.index)).abs().max()),
    })
    return w


cl_mod.v2_causal_hsp_closed_loop = _hook

# ---- configurations ----------------------------------------------------------
DRIVER_SPECS = [s for s in DRIVER_CATALOGUE if s.name not in rpi.DROP_DRIVERS]
UNIVERSE = rpi.UNIVERSE_FILE.read_text().strip().split(",")


def _cfg(tag):
    with (RESULTS / tag / "shakedown_bundle.pkl").open("rb") as fh:
        return pickle.load(fh)["config"]


GROUPS = {
    "v0_w252": ["phase_i_v0_w252"] + [f"phase_i_v0_w252_k{k}" for k in (10, 14, 17, 20, 25)],
    "v0_w504": ["phase_i_v0_w504"] + [f"phase_i_v0_w504_k{k}" for k in (10, 14, 17, 20, 25)],
    "dyno_w252": (["phase_i_v1_w252", "phase_i_v2_w252"]
                  + [f"phase_i_v1_w252_k{k}" for k in (10, 14, 17, 20, 25)]
                  + [f"phase_i_v2_w252_a{a}_g{g}" for a in (0.4, 0.6, 0.8) for g in (0.1, 0.3, 0.5)]),
    "dyno_w504": (["phase_i_v1_w504", "phase_i_v2_w504"]
                  + [f"phase_i_v1_w504_k{k}" for k in (10, 14, 17, 20, 25)]),
    "varl_w252": ["phase_i_v1_varlingam_w252", "phase_i_v2_varlingam_w252"],
    "varl_w504": ["phase_i_v1_varlingam_w504", "phase_i_v2_varlingam_w504"],
}


def run_one(tag: str, mode: str, sens_kwargs: dict | None = None, out_tag: str | None = None):
    cfg = _cfg(tag) if out_tag is None else _cfg("phase_i_v1_w252")
    MODE["mode"] = mode
    n_check = len(CHECK)
    out = OUT / "runs" / (out_tag or tag) / mode
    disc_kw = {"prune": False} if cfg["discovery_method"] == "varlingam" else None
    if cfg["selection_method"] == "correlation":
        disc_kw = None
    t0 = time.time()
    res = run_shakedown(
        start=rpi.DATA_START, end=rpi.DATA_END, backtest_start=rpi.BACKTEST_START,
        universe_override=UNIVERSE, driver_specs=DRIVER_SPECS,
        K_default=cfg["K_default"], use_k_calibration=False,
        window_size=cfg["window_size"], lookback_days=cfg["window_size"],
        holding_days=21, rebalance_step_days=21, transaction_cost_bps=5.0,
        alpha=cfg["alpha"], gamma_ema=cfg["gamma_ema"],
        selection_method=cfg["selection_method"], discovery_method=cfg["discovery_method"],
        discovery_kwargs=disc_kw, sensitivities_kwargs=sens_kwargs,
        tag=out_tag or tag, output_dir=out, use_cache=True, discovery_cache=True,
    )
    bt = res.closed_loop.backtest
    return bt, time.time() - t0, CHECK[n_check:]


def compare(bt, ref_bt) -> dict:
    ref = {pd.Timestamp(r.rebalance_date): r.weights for r in ref_bt.rebalances}
    d = []
    for r in bt.rebalances:
        w0 = ref[pd.Timestamp(r.rebalance_date)]
        union = sorted(set(w0.index) | set(r.weights.index))
        d.append(float((r.weights.reindex(union).fillna(0) - w0.reindex(union).fillna(0)).abs().max()))
    return {"max_abs_dw": max(d), "n_rebalances_dw_gt_0": int(sum(x > 0 for x in d)),
            "n_rebalances": len(d)}


def load_bt(path: Path):
    with path.open("rb") as fh:
        return pickle.load(fh)["backtest"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--group", required=True, choices=list(GROUPS))
    args = p.parse_args()
    logging.basicConfig(level=logging.WARNING)
    warnings.filterwarnings("ignore")
    rows = []
    for mode in ("off", "published"):
        for tag in GROUPS[args.group]:
            before = dict(STATS)
            bt, dt, chk = run_one(tag, mode)
            stored = load_bt(RESULTS / tag / "closed_loop.pkl")
            row = {"tag": tag, "mode": mode, "runtime_s": round(dt, 1),
                   "sharpe": annualised_sharpe(bt.nav_net.pct_change().dropna()),
                   "sharpe_stored": annualised_sharpe(stored.nav_net.pct_change().dropna()),
                   **{f"vs_stored_{k}": v for k, v in compare(bt, stored).items()},
                   **{f"d_{k}": STATS[k] - before[k] for k in STATS}}
            if mode == "published":
                off_bt = load_bt(OUT / "runs" / tag / "off" / "closed_loop.pkl")
                row.update({f"vs_off_{k}": v for k, v in compare(bt, off_bt).items()})
                sb_off = pickle.load((OUT / "runs" / tag / "off" / "shakedown_bundle.pkl").open("rb"))
                sb_pub = pickle.load((OUT / "runs" / tag / "published" / "shakedown_bundle.pkl").open("rb"))
                so, sp = sb_off["selected_drivers_per_rebalance"], sb_pub["selected_drivers_per_rebalance"]
                row["n_rebalances_selection_differs_from_off"] = int(
                    sum(list(so[k]) != list(sp.get(k, [])) for k in so))
                c = pd.DataFrame(chk)
                if len(c):
                    row.update({
                        "check_max_abs_B_diff_float32": float(c.max_abs_B_nearestPD_minus_nearest_psd.max()),
                        "check_max_abs_B_diff_float64": float(c.max_abs_B_float64.max()),
                        "check_max_nearestPD_iters": int(c.nearestPD_iterations.max()),
                        "check_max_abs_w_diff_nearestPD_vs_nearest_psd": float(c.max_abs_w_nearestPD_minus_nearest_psd.max()),
                        "check_n_rebalances_w_differ": int((c.max_abs_w_nearestPD_minus_nearest_psd > 0).sum()),
                    })
            rows.append(row)
            print(json.dumps(row, default=str), flush=True)
            pd.DataFrame(rows).to_csv(OUT / f"summary_{args.group}.csv", index=False)
    if FF_LOG:
        pd.DataFrame(FF_LOG).to_csv(OUT / f"ffnn_trained_{args.group}.csv", index=False)


if __name__ == "__main__":
    main()
