"""Check every regenerated results/<tag>/closed_loop.pkl against expectations.

  config   must equal the arXiv v1 bundle's (~/thesis-arxiv-v1-results)
  weights  must equal the v1 bundle's, or for first-phase HSP cells and the
           seed audit the published-step replay's
           (scratch_hsp_projection/runs/<tag>/published)
  net NAV  must equal the stored-weight simple-return recomputation
           (scratch_hsp_checks/logret/hsp_published/results_simple/<tag>)

Writes scratch_hsp_projection/verify_regenerated.csv.
"""
from __future__ import annotations

import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pipeline.evaluation.metrics import annualised_sharpe   # noqa: E402

BACKUP = Path.home() / "thesis-arxiv-v1-results"
PROJ = ROOT / "scratch_hsp_projection" / "runs"
SIMPLE = ROOT / "scratch_hsp_checks" / "logret" / "hsp_published" / "results_simple"


def load(path: Path) -> dict:
    with path.open("rb") as fh:
        return pickle.load(fh)


def weights(bt) -> dict:
    return {pd.Timestamp(r.rebalance_date): r.weights for r in bt.rebalances}


def max_dw(a, b) -> float:
    if a.keys() != b.keys():
        return float("inf")
    out = 0.0
    for t in a:
        u = sorted(set(a[t].index) | set(b[t].index))
        out = max(out, float((a[t].reindex(u).fillna(0) - b[t].reindex(u).fillna(0)).abs().max()))
    return out


def main() -> None:
    rows = []
    for tag in sorted(d.parent.name for d in BACKUP.glob("*/closed_loop.pkl")):
        new_path = ROOT / "results" / tag / "closed_loop.pkl"
        if not new_path.exists():
            rows.append({"tag": tag, "status": "missing"})
            continue
        new, old = load(new_path), load(BACKUP / tag / "closed_loop.pkl")
        hsp = (tag.startswith("phase_i_") and not tag.startswith("phase_i_v0prime")) \
            or tag.startswith("phase_ii_seed_audit")
        ref_w = load(PROJ / tag / "published" / "closed_loop.pkl")["backtest"] if hsp else old["backtest"]
        exp = load(SIMPLE / tag / "closed_loop.pkl")["backtest"]
        cfg_new, cfg_old = new.get("config") or {}, old.get("config") or {}
        cfg_diff = sorted(k for k in set(cfg_new) | set(cfg_old)
                          if repr(cfg_new.get(k)) != repr(cfg_old.get(k)))
        nb = new["backtest"]
        nav_err = (float(np.max(np.abs(nb.nav_net.to_numpy() - exp.nav_net.to_numpy())))
                   if len(nb.nav_net) == len(exp.nav_net) else float("inf"))
        s_new = annualised_sharpe(nb.nav_net.pct_change().dropna())
        s_exp = annualised_sharpe(exp.nav_net.pct_change().dropna())
        rows.append({"tag": tag, "status": "ok", "config_keys_differ": ";".join(cfg_diff),
                     "max_abs_dw_vs_expected": max_dw(weights(nb), weights(ref_w)),
                     "max_abs_nav_net_err_vs_expected": nav_err,
                     "sharpe_new": s_new, "sharpe_expected": s_exp,
                     "sharpe_v1": annualised_sharpe(old["backtest"].nav_net.pct_change().dropna())})
    df = pd.DataFrame(rows)
    df.to_csv(Path(__file__).resolve().parent / "verify_regenerated.csv", index=False)
    ok = df[df.status == "ok"]
    print(f"bundles: {len(df)}, regenerated: {len(ok)}, missing: {(df.status == 'missing').sum()}")
    if len(ok):
        print("config differs:", ok.loc[ok.config_keys_differ.fillna("") != "", ["tag", "config_keys_differ"]].to_string(index=False) or "none")
        print("max |dw| vs expected:", ok.max_abs_dw_vs_expected.max(),
              "| cells with dw > 0:", int((ok.max_abs_dw_vs_expected > 0).sum()))
        print("max |nav err| vs expected:", ok.max_abs_nav_net_err_vs_expected.max(),
              "| cells with err > 1e-12:", int((ok.max_abs_nav_net_err_vs_expected > 1e-12).sum()))
        bad = ok[(ok.max_abs_dw_vs_expected > 0) | (ok.max_abs_nav_net_err_vs_expected > 1e-12)]
        if len(bad):
            print(bad[["tag", "max_abs_dw_vs_expected", "max_abs_nav_net_err_vs_expected",
                       "sharpe_new", "sharpe_expected"]].to_string(index=False))


if __name__ == "__main__":
    main()
