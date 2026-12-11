"""Recompute every stored backtest with simple returns in place of log returns.

The pipeline makes daily log returns (shakedown.py:224), builds prices as
cumprod(1 + r) (closed_loop.py:265) and the backtest takes pct_change of those
prices (backtest.py:104). So the backtest compounds log returns as if they
were simple returns. Here I keep every stored weight vector, holding period,
turnover and cost rate, and replace r with exp(r) - 1 before the same
cumprod / pct_change steps.

For each results/<tag>/closed_loop.pkl:
  * "log" track: the pipeline's arithmetic replayed from the stored weights;
    checked against the stored gross and net NAV (should be exact);
  * "simple" track: the same arithmetic on exp(r) - 1.
The simple-return backtest is pickled to
scratch_hsp_checks/logret/results_simple/<tag>/closed_loop.pkl in the shape
the collation scripts read. results_log/<tag> is a symlink to the original
bundle directory (read-only use), so both tracks run through the same code.

Guards: assets.fetch_one is replaced by a cache-only reader, and WRDS,
Yahoo and cache writes raise. (A Python socket guard alone does not stop
WRDS: psycopg connects through libpq.)

Usage: python scratch_hsp_checks/logret/build_corrected.py
"""
from __future__ import annotations

import json
import os
import pickle
import socket
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))


def _blocked(*a, **k):
    raise RuntimeError("NETWORK BLOCKED by scratch_hsp_checks guard")


socket.socket.connect = _blocked          # type: ignore[assignment]
socket.socket.connect_ex = _blocked       # type: ignore[assignment]
socket.create_connection = _blocked       # type: ignore[assignment]

from pipeline.data import assets                                     # noqa: E402


def _no_write(*a, **k):
    raise RuntimeError("price-cache write blocked by scratch_hsp_checks guard")


def _no_fetch(*a, **k):
    raise RuntimeError("price fetch blocked: cache miss")


assets._write_cache = _no_write
assets.fetch_from_wrds = _no_fetch
assets.fetch_from_yfinance = _no_fetch
CACHE_SLICED: list[str] = []


def _fetch_one_offline(ticker, start, end, use_cache=True, prefer=("wrds", "yfinance")):
    """Offline stand-in for assets.fetch_one (assets.py:168-196).

    A cached series that covers [start, end] is returned exactly as
    fetch_one returns it. For a ticker listed after `start` the real
    fetch_one goes to WRDS and returns the WRDS series sliced to
    [start, end]; the cache file holds that WRDS series, so I return it
    sliced the same way instead of fetching. A missing file raises.
    """
    ticker = assets._normalise_ticker(ticker)
    cached = assets._read_cache(ticker)
    if cached is None:
        raise RuntimeError(f"no cached prices for {ticker}: stop (would need a fetch)")
    series, src = cached
    if not (series.index.min() <= start and series.index.max() >= end):
        CACHE_SLICED.append(f"{assets.PRICES_DIR.name}/{ticker}")
    return series.loc[start:end], src


assets.fetch_one = _fetch_one_offline

from pipeline.portfolio.backtest import (                            # noqa: E402
    BacktestResult, RebalanceRecord, _annualised_sharpe,
)
from pipeline.evaluation.metrics import annualised_sharpe            # noqa: E402

RESULTS = ROOT / "results"
UNIVERSE_FILE = ROOT / "scripts" / "phase_i_universe.txt"
PANELS = {
    # Same dates as scripts/run_phase_i.py and scripts/run_phase_ii.py.
    "main": ("2005-01-03", "2024-12-31", ROOT / "cache" / "prices"),
    # Same dates and cache as scripts/run_oos_slice.py.
    "oos": ("2022-07-01", "2026-08-14", ROOT / "cache" / "prices_oos"),
}


def daily_panels(which: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    start, end, prices_dir = PANELS[which]
    assets.PRICES_DIR = prices_dir
    universe = UNIVERSE_FILE.read_text().strip().split(",")
    prices = assets.fetch_prices(universe, pd.Timestamp(start), pd.Timestamp(end),
                                 use_cache=True).prices
    logret = np.log(prices / prices.shift(1)).iloc[1:]           # shakedown.py:224
    simple = np.expm1(logret)
    out = []
    for r in (logret, simple):
        p = (1.0 + r.fillna(0.0)).cumprod()                       # closed_loop.py:265
        out.append(p.sort_index().pct_change())                   # backtest.py:103-104
    return out[0], out[1]


def replay(bt: BacktestResult, daily: pd.DataFrame) -> BacktestResult:
    """backtest.py:106-183 with the stored weights and turnover."""
    bps = float(bt.meta["transaction_cost_bps"])
    recs, nav_g, nav_n, nav_idx = [], [1.0], [1.0], []
    for rec in bt.rebalances:
        idx = rec.holding_returns.index
        held = daily.loc[idx, rec.asset_names].fillna(0.0)
        w = rec.weights
        port = held @ w
        net = port.copy()
        if len(net) > 0:
            net.iloc[0] = net.iloc[0] - rec.turnover * (bps / 10_000)
        reward = _annualised_sharpe(port) - _annualised_sharpe(held.mean(axis=1))
        nav_idx.extend(idx)
        for x in port:
            nav_g.append(nav_g[-1] * (1.0 + x))
        for x in net:
            nav_n.append(nav_n[-1] * (1.0 + x))
        recs.append(RebalanceRecord(
            index=rec.index, rebalance_date=rec.rebalance_date,
            holding_end=rec.holding_end, asset_names=rec.asset_names,
            weights=w, turnover=rec.turnover, holding_returns=port,
            holding_returns_net=net, holding_reward=reward))
    first = bt.rebalances[0].rebalance_date
    index = pd.DatetimeIndex([first] + nav_idx[:len(nav_g) - 1])
    return BacktestResult(
        rebalances=recs,
        nav_gross=pd.Series(nav_g, index=index, name="nav_gross"),
        nav_net=pd.Series(nav_n, index=index, name="nav_net"),
        meta=dict(bt.meta))


def main() -> None:
    tags = sorted(p.parent.name for p in RESULTS.glob("*/closed_loop.pkl"))
    panels = {k: daily_panels(k) for k in PANELS}
    (OUT / "results_simple").mkdir(exist_ok=True)
    (OUT / "results_log").mkdir(exist_ok=True)
    rows = []
    for tag in tags:
        with (RESULTS / tag / "closed_loop.pkl").open("rb") as fh:
            d = pickle.load(fh)
        bt = d["backtest"]
        d_log, d_simple = panels["oos" if tag.startswith("oos_") else "main"]
        rl = replay(bt, d_log)
        rs = replay(bt, d_simple)
        nav_err = float(np.max(np.abs(rl.nav_net.to_numpy() - bt.nav_net.to_numpy())))
        gross_err = float(np.max(np.abs(rl.nav_gross.to_numpy() - bt.nav_gross.to_numpy())))
        idx_ok = bool(rl.nav_net.index.equals(bt.nav_net.index))
        rew_err = float(max(abs(a.holding_reward - b.holding_reward)
                            for a, b in zip(rl.rebalances, bt.rebalances)))
        r_stored = bt.nav_net.pct_change().dropna()
        r_simple = rs.nav_net.pct_change().dropna()
        rows.append({
            "tag": tag, "n_rebalances": len(bt.rebalances),
            "cost_bps": bt.meta["transaction_cost_bps"],
            "replay_log_max_abs_nav_net_err": nav_err,
            "replay_log_max_abs_nav_gross_err": gross_err,
            "replay_log_max_abs_reward_err": rew_err,
            "replay_log_index_equal": idx_ok,
            "sharpe_log_stored": annualised_sharpe(r_stored),
            "sharpe_simple": annualised_sharpe(r_simple),
            "nav_final_log_stored": float(bt.nav_net.iloc[-1]),
            "nav_final_simple": float(rs.nav_net.iloc[-1]),
        })
        dest = OUT / "results_simple" / tag
        dest.mkdir(exist_ok=True)
        with (dest / "closed_loop.pkl").open("wb") as fh:
            pickle.dump({"config": d.get("config"), "backtest": rs}, fh)
        link = OUT / "results_log" / tag
        if not link.exists():
            os.symlink(RESULTS / tag, link, target_is_directory=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "per_bundle_sharpe.csv", index=False)

    # Seed audit: same formula as scripts/run_seed_audit.py:44-46 (ddof=1).
    sa = pd.read_csv(RESULTS / "seed_audit.csv")
    sa.to_csv(OUT / "results_log" / "seed_audit.csv", index=False) \
        if not (OUT / "results_log" / "seed_audit.csv").exists() else None
    sa_s = sa.copy()
    for i, seed in enumerate(sa.seed):
        tag = f"phase_ii_seed_audit_v1_w252_s{seed}"
        with (OUT / "results_simple" / tag / "closed_loop.pkl").open("rb") as fh:
            nav = pickle.load(fh)["backtest"].nav_net
        r = nav.pct_change().dropna()
        years = (nav.index[-1] - nav.index[0]).days / 365.25
        sa_s.loc[i, "sharpe"] = float(r.mean() / r.std() * np.sqrt(252))
        sa_s.loc[i, "cagr"] = float(nav.iloc[-1] ** (1 / years) - 1)
        sa_s.loc[i, "max_drawdown"] = float((nav / nav.cummax() - 1).min())
        sa_s.loc[i, "nav_net"] = float(nav.iloc[-1])
    sa_s.to_csv(OUT / "results_simple" / "seed_audit.csv", index=False)

    summary = {
        "n_bundles": len(df),
        "max_replay_log_nav_net_err": float(df.replay_log_max_abs_nav_net_err.max()),
        "max_replay_log_nav_gross_err": float(df.replay_log_max_abs_nav_gross_err.max()),
        "max_replay_log_reward_err": float(df.replay_log_max_abs_reward_err.max()),
        "all_index_equal": bool(df.replay_log_index_equal.all()),
        "n_exact_nav_net": int((df.replay_log_max_abs_nav_net_err == 0).sum()),
        "tickers_read_from_cache_without_full_coverage": sorted(set(CACHE_SLICED)),
    }
    (OUT / "build_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
