"""Numbers for the paper revision that the committed CSVs do not hold.

Run from the repo root on main (6fde54f or later), after the regeneration:

    .venv/bin/python -m scratch_hsp_checks.paper_update.paper_numbers

It reads the regenerated closed_loop.pkl bundles under results/ and writes
nothing outside this folder. No network calls.

1. The SPA families of robust_stats.py, rerun with STRUCT-RP (D3) or
   COANCESTRY-HRP (D4) left out, to see which candidate drives the rejections
   of the pre-registered families. The first rows reproduce the committed
   macros as a sanity check.
2. Annualised mean, volatility and Sharpe of every SPA candidate at 252 days.
3. The ridge-Granger SEMCOV-HRP contrast against DYNOTEARS at 252 days.
4. The transaction-cost sweep (net Sharpe of the cost0/10/20 bundles).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from scripts import robust_stats as rs
from scripts.collate_phase_ii import _contrast, _load_returns

OUT = Path(__file__).resolve().parent


def main() -> None:
    tags = {**rs._all_trial_tags(), **rs._phase_ii_tags()}
    returns, _ = rs.load_return_matrix(tags)
    print(f"loaded {returns.shape[1]} configurations over {len(returns)} days")
    out: dict = {"spa": [], "candidates_252": [], "granger": None, "cost": []}

    def fam(bench: str, cands: list[str]) -> list[str]:
        return [c for c in rs.drop_duplicate_configs(returns, [bench] + cands) if c != bench]

    def skel_cands(w: int, allocs: tuple[str, ...]) -> list[str]:
        return [c for c in returns.columns
                if (c.startswith(tuple(f"{s}-{a}_" for s in ("DYNO", "VARL") for a in allocs))
                    or c == f"V0prime_w{w}")
                and c.endswith(f"_w{w}") and "_tau" not in c]

    def dir_cands(w: int, fam_ids: tuple[str, ...]) -> list[str]:
        return [c for c in returns.columns
                if c.split("_")[0] in {f"{s}-D{v}" for s in ("DYNO", "VARL") for v in fam_ids}
                and c.endswith(f"_w{w}") and "_tau" not in c]

    variants = {
        "full": (rs.PHASE_II_ALLOCS, rs.DIRECTION_FAMILY_PRE),
        "full_minus_D3": (tuple(a for a in rs.PHASE_II_ALLOCS if a != "D3"),
                          tuple(v for v in rs.DIRECTION_FAMILY_PRE if v != "3")),
        "full_minus_D4": (tuple(a for a in rs.PHASE_II_ALLOCS if a != "D4"),
                          tuple(v for v in rs.DIRECTION_FAMILY_PRE if v != "4")),
        "narrowed": (rs.REPORTED_ALLOCS, rs.DIRECTION_FAMILY),
    }
    for w in rs.PHASE_II_WINDOWS:
        for label, (skel_allocs, dir_ids) in variants.items():
            sb = f"CORR-HRP_w{w}"
            db = f"V0prime_w{w}" if f"V0prime_w{w}" in returns.columns else f"DYNO-D0_w{w}"
            ps = rs.run_spa(returns, sb, fam(sb, skel_cands(w, skel_allocs)))["spa_consistent"]
            pdir = rs.run_spa(returns, db, fam(db, dir_cands(w, dir_ids)))["spa_consistent"]
            row = {"window": w, "set": label, "family_i_p": round(ps, 3), "family_ii_p": round(pdir, 3)}
            print(row)
            out["spa"].append(row)

    # Pooled, full and full minus D3.
    def pool_skel(allocs):
        return [c for c in returns.columns
                if (c.startswith(tuple(f"{s}-{a}_" for s in ("DYNO", "VARL") for a in allocs))
                    or c.startswith("V0prime_w")) and "_tau" not in c]

    def pool_dir(ids):
        return [c for c in returns.columns
                if c.split("_")[0] in {f"{s}-D{v}" for s in ("DYNO", "VARL") for v in ids}
                and "_tau" not in c]

    for label, (skel_allocs, dir_ids) in variants.items():
        ps = rs.run_spa(returns, "CORR-HRP_w252", fam("CORR-HRP_w252", pool_skel(skel_allocs)))["spa_consistent"]
        pdir = rs.run_spa(returns, "V0prime_w252", fam("V0prime_w252", pool_dir(dir_ids)))["spa_consistent"]
        row = {"window": "pooled", "set": label, "family_i_p": round(ps, 3), "family_ii_p": round(pdir, 3)}
        print(row)
        out["spa"].append(row)

    # Mean, volatility and Sharpe at 252 days.
    for c in ["CORR-HRP_w252", "V0prime_w252"] + [f"{s}-{a}_w252" for s in ("DYNO", "VARL")
                                                   for a in rs.PHASE_II_ALLOCS]:
        if c not in returns.columns:
            continue
        r = returns[c]
        out["candidates_252"].append({
            "config": c,
            "ann_mean": round(float(r.mean() * 252), 4),
            "ann_vol": round(float(r.std(ddof=0) * np.sqrt(252)), 4),
            "sharpe": round(float(r.mean() / r.std(ddof=0) * np.sqrt(252)), 4),
        })
    print(pd.DataFrame(out["candidates_252"]).to_string())

    # Ridge-Granger SEMCOV-HRP against DYNOTEARS SEMCOV-HRP at 252 days.
    g = _load_returns("phase_ii_granger_D1_w252")
    d = _load_returns("phase_ii_dynotears_D1_w252")
    out["granger"] = _contrast("GRANGER-DYNO@D1", g, d, 252, "granger")
    print(out["granger"])

    # The transaction-cost sweep.
    from pipeline.evaluation.metrics import annualised_sharpe
    for a in ("D0", "D1", "D2s"):
        for w in (252, 504):
            row = {"allocator": a, "window": w}
            for cost in ("0", "", "10", "20"):
                tag = f"phase_ii_dynotears_{a}_w{w}" + (f"_cost{cost}" if cost else "")
                r = _load_returns(tag)
                row[f"cost{cost or '5'}"] = None if r is None else round(float(annualised_sharpe(r)), 4)
            out["cost"].append(row)
    print(pd.DataFrame(out["cost"]).to_string())

    (OUT / "paper_numbers.json").write_text(json.dumps(out, indent=2, default=float))


if __name__ == "__main__":
    sys.exit(main())


def struct_rp_vs_corr() -> list[dict]:
    """STRUCT-RP (D3) against CORRELATION-HRP, net Sharpe, both methods, all windows."""
    rows = []
    for m in ("dynotears", "varlingam"):
        for w in (189, 252, 378, 504):
            a = _load_returns(f"phase_ii_{m}_D3_w{w}")
            b = _load_returns(f"phase_ii_corr_hrp_w{w}")
            rows.append(_contrast("D3-CORR", a, b, w, m))
    return rows
