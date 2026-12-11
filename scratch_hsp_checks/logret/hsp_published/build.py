"""Log-return check, rerun with the published-step HSP weights.

Sources: every results/<tag>/closed_loop.pkl, except the 39 first-phase HSP
tags and the 20 seed-audit tags, which come from
scratch_hsp_projection/runs/<tag>/published/closed_loop.pkl (the HSP rerun
with HSP's published clustering step).

Two tracks, written here:
  results_log/<tag>     symlink to the source bundle directory ("current":
                        the pipeline's log-as-simple compounding, new HSP)
  results_simple/<tag>  the same stored weights, turnover, holding periods
                        and cost rate, recompounded with exp(r) - 1
The replay arithmetic and the offline guards are those of
../build_corrected.py (imported). The log replay of every source bundle must
reproduce its stored gross and net NAV exactly.

Usage: python scratch_hsp_checks/logret/hsp_published/build.py
"""
from __future__ import annotations

import json
import os
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import build_corrected as bc   # noqa: E402  (installs the cache-only price reader and guards)

ROOT = bc.ROOT
RESULTS = ROOT / "results"
PROJ = ROOT / "scratch_hsp_projection" / "runs"


def source_dir(tag: str) -> Path:
    p = PROJ / tag / "published"
    if (tag.startswith("phase_i_") and not tag.startswith("phase_i_v0prime")) \
            or tag.startswith("phase_ii_seed_audit"):
        if not (p / "closed_loop.pkl").exists():
            raise FileNotFoundError(f"no published-step bundle for {tag}")
        return p
    return RESULTS / tag


def sharpe_ddof1(nav: pd.Series) -> float:
    r = nav.pct_change().dropna()
    return float(r.mean() / r.std() * np.sqrt(252))


def main() -> None:
    tags = sorted(p.parent.name for p in RESULTS.glob("*/closed_loop.pkl"))
    panels = {k: bc.daily_panels(k) for k in bc.PANELS}
    for d in ("results_log", "results_simple"):
        (HERE / d).mkdir(exist_ok=True)
    rows = []
    for tag in tags:
        src = source_dir(tag)
        with (src / "closed_loop.pkl").open("rb") as fh:
            d = pickle.load(fh)
        bt = d["backtest"]
        d_log, d_simple = panels["oos" if tag.startswith("oos_") else "main"]
        rl, rs = bc.replay(bt, d_log), bc.replay(bt, d_simple)
        rows.append({
            "tag": tag, "source": "hsp_published" if src != RESULTS / tag else "committed",
            "replay_log_max_abs_nav_net_err": float(np.max(np.abs(rl.nav_net.to_numpy() - bt.nav_net.to_numpy()))),
            "replay_log_max_abs_nav_gross_err": float(np.max(np.abs(rl.nav_gross.to_numpy() - bt.nav_gross.to_numpy()))),
            "replay_log_index_equal": bool(rl.nav_net.index.equals(bt.nav_net.index)),
            "sharpe_current": bc.annualised_sharpe(bt.nav_net.pct_change().dropna()),
            "sharpe_simple": bc.annualised_sharpe(rs.nav_net.pct_change().dropna()),
        })
        dest = HERE / "results_simple" / tag
        dest.mkdir(exist_ok=True)
        with (dest / "closed_loop.pkl").open("wb") as fh:
            pickle.dump({"config": d.get("config"), "backtest": rs}, fh)
        link = HERE / "results_log" / tag
        if link.is_symlink():
            link.unlink()
        os.symlink(src, link, target_is_directory=True)

    # seed_audit.csv for each track (scripts/run_seed_audit.py:44-61 formula).
    for track in ("log", "simple"):
        out = []
        for s in range(20):
            tag = f"phase_ii_seed_audit_v1_w252_s{s}"
            with (HERE / f"results_{track}" / tag / "closed_loop.pkl").open("rb") as fh:
                nav = pickle.load(fh)["backtest"].nav_net
            years = (nav.index[-1] - nav.index[0]).days / 365.25
            out.append({"sharpe": sharpe_ddof1(nav), "cagr": float(nav.iloc[-1] ** (1 / years) - 1),
                        "max_drawdown": float((nav / nav.cummax() - 1).min()),
                        "nav_net": float(nav.iloc[-1]), "seed": s})
        pd.DataFrame(out).to_csv(HERE / f"results_{track}" / "seed_audit.csv", index=False)

    df = pd.DataFrame(rows)
    df.to_csv(HERE / "per_bundle_sharpe.csv", index=False)
    summary = {
        "n_bundles": len(df),
        "n_from_hsp_published": int((df.source == "hsp_published").sum()),
        "max_replay_log_nav_net_err": float(df.replay_log_max_abs_nav_net_err.max()),
        "max_replay_log_nav_gross_err": float(df.replay_log_max_abs_nav_gross_err.max()),
        "all_index_equal": bool(df.replay_log_index_equal.all()),
        "tickers_read_from_cache_without_full_coverage": sorted(set(bc.CACHE_SLICED)),
    }
    (HERE / "build_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
