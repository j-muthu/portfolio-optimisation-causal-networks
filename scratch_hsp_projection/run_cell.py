"""Run one launcher from scripts/ offline.

    python scratch_hsp_projection/run_cell.py scripts.run_phase_ii --method dynotears ...

Installs three guards, then runs the module as __main__ with the given args:
  * sockets raise;
  * prices are read from the cache only. The real assets.fetch_one sends the
    six tickers listed after 2005 (ABBV, MA, META, PM, PSX, TMUS) to
    fetch_from_wrds every run, which answers from cache/wrds and rewrites
    their cache/prices files; with several runs in parallel that rewrite is
    unsafe, so here they are read and sliced exactly as fetch_one returns them;
  * a discovery-cache miss raises instead of starting an hours-long refit.
Everything else (FFNN cache reads and writes included) is the pipeline's own.
"""
from __future__ import annotations

import runpy
import socket
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def _blocked(*a, **k):
    raise RuntimeError("network blocked by run_cell guard")


socket.socket.connect = _blocked          # type: ignore[assignment]
socket.socket.connect_ex = _blocked       # type: ignore[assignment]
socket.create_connection = _blocked       # type: ignore[assignment]

from pipeline.data import assets          # noqa: E402


def _no(*a, **k):
    raise RuntimeError("price fetch / price-cache write blocked by run_cell guard")


def _fetch_one_offline(ticker, start, end, use_cache=True, prefer=("wrds", "yfinance")):
    ticker = assets._normalise_ticker(ticker)
    cached = assets._read_cache(ticker)
    if cached is None:
        raise RuntimeError(f"no cached prices for {ticker}")
    series, src = cached
    return series.loc[start:end], src


assets._write_cache = _no
assets.fetch_from_wrds = _no
assets.fetch_from_yfinance = _no
assets.fetch_one = _fetch_one_offline

# yfinance (curl_cffi) and the curl fallback in drivers._http_get_text do not
# go through Python's socket module, so block them directly. A driver series
# the cache does not cover then raises instead of being fetched live.
import yfinance                           # noqa: E402
from pipeline.data import drivers         # noqa: E402

yfinance.download = _no
drivers._http_get_text = _no

import pipeline.stage1_pipeline as s1_mod                              # noqa: E402
from pipeline.discovery.cache import CACHE_DIR, discovery_cache_key   # noqa: E402

_orig_disc = s1_mod.load_or_compute_discovery


def _disc_hit_only(compute_fn, *, joint_window, driver_columns, asset_columns, method,
                   discovery_kwargs, use_cache):
    key = discovery_cache_key(joint_window, driver_columns, asset_columns, method,
                              discovery_kwargs)
    if use_cache and not (CACHE_DIR / f"{key}.pkl").exists():
        raise RuntimeError(f"discovery cache miss ({method}, {joint_window.index[-1].date()})")
    return _orig_disc(compute_fn, joint_window=joint_window, driver_columns=driver_columns,
                      asset_columns=asset_columns, method=method,
                      discovery_kwargs=discovery_kwargs, use_cache=use_cache)


s1_mod.load_or_compute_discovery = _disc_hit_only

if __name__ == "__main__":
    module, args = sys.argv[1], sys.argv[2:]
    sys.argv = [module] + args
    runpy.run_module(module, run_name="__main__", alter_sys=True)
