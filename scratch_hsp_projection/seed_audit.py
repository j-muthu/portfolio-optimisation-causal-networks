"""Seed audit (scripts/run_seed_audit.py) under the committed and the
published clustering.

V1 DYNOTEARS, 252 days, K = 17, FFNN cache off, one seed per call. Per-seed
sensitivities were never saved (each results/phase_ii_seed_audit_* bundle
holds only weights), so every window's network is retrained in memory on the
default device at the given seed and nothing is written to cache/. The
trained networks are memoised, so the published-mode run reuses them unless
the feedback loop changes a selection.

Usage: python scratch_hsp_projection/seed_audit.py --seeds 1 2 3
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from pathlib import Path

import pandas as pd

OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT))
import replay_hsp as r   # noqa: E402  (installs every guard and memo)


def sharpe_ddof1(nav: pd.Series) -> float:
    """scripts/run_seed_audit.py:44-46 (pandas std, ddof=1)."""
    x = nav.pct_change().dropna()
    return float(x.mean() / x.std() * 252 ** 0.5)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=int, nargs="+", required=True)
    args = p.parse_args()
    warnings.filterwarnings("ignore")
    rows = []
    for seed in args.seeds:
        tag = f"phase_ii_seed_audit_v1_w252_s{seed}"
        for mode in ("off", "published"):
            before = dict(r.STATS)
            t0 = time.time()
            bt, dt, _ = r.run_one("phase_i_v1_w252", mode,
                                  sens_kwargs={"seed": seed, "use_cache": False},
                                  out_tag=tag)
            row = {"seed": seed, "mode": mode, "runtime_s": round(time.time() - t0, 1),
                   "sharpe": sharpe_ddof1(bt.nav_net),
                   "d_ffnn_trained": r.STATS["ffnn_trained"] - before["ffnn_trained"]}
            stored = r.load_bt(r.RESULTS / tag / "closed_loop.pkl")
            row["sharpe_stored"] = sharpe_ddof1(stored.nav_net)
            row.update({f"vs_stored_{k}": v for k, v in r.compare(bt, stored).items()})
            rows.append(row)
            print(json.dumps(row), flush=True)
            pd.DataFrame(rows).to_csv(
                OUT / f"seed_audit_{'_'.join(map(str, args.seeds))}.csv", index=False)


if __name__ == "__main__":
    main()
