"""Inspect the stored V0 bundles (read-only)."""
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

for tag in ("phase_i_v0_w252", "phase_i_v0_w504"):
    d = ROOT / "results" / tag
    with (d / "closed_loop.pkl").open("rb") as fh:
        cl = pickle.load(fh)
    with (d / "shakedown_bundle.pkl").open("rb") as fh:
        sb = pickle.load(fh)
    print("=" * 70, tag)
    print("closed_loop keys:", list(cl.keys()))
    print("config:", cl["config"])
    bt = cl["backtest"]
    print("backtest type:", type(bt), [a for a in dir(bt) if not a.startswith("_")])
    rec = bt.rebalances[0]
    print("rebalance record type:", type(rec), [a for a in dir(rec) if not a.startswith("_")])
    print("n rebalances:", len(bt.rebalances), bt.rebalances[0].rebalance_date, bt.rebalances[-1].rebalance_date)
    print("weights[0] head:", rec.weights.sort_values(ascending=False).head(3).to_dict(), "n=", len(rec.weights))
    ch = cl["credit_history"]
    print("credit_history[0] type:", type(ch[0]), [a for a in dir(ch[0]) if not a.startswith("_")] if ch[0] is not None else None)
    print("shakedown keys:", list(sb.keys()))
    print("shakedown config:", sb["config"])
    print("n universe:", len(sb["universe"]), "n drivers:", len(sb["driver_columns"]), "n assets:", len(sb["asset_columns"]))
    sel = sb["selected_drivers_per_rebalance"]
    k0 = list(sel)[0]
    print("selected drivers first:", k0, sel[k0], "K=", len(sel[k0]))
    print("K counts:", pd.Series([len(v) for v in sel.values()]).value_counts().to_dict())
    r = bt.nav_net.pct_change().dropna()
    from pipeline.evaluation.metrics import annualised_sharpe
    print("net Sharpe (collate method):", annualised_sharpe(r))
