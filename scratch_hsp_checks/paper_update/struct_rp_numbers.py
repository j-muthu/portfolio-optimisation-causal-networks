"""Numbers for the STRUCT-RP paragraph of the paper (Section 5.4).

Run from the repo root on main (6fde54f or later), after the regeneration:

    .venv/bin/python -m scratch_hsp_checks.paper_update.struct_rp_numbers \
        > scratch_hsp_checks/paper_update/struct_rp_numbers.out

It reads the regenerated closed_loop.pkl bundles under results/ and writes
struct_rp_numbers.json next to this file. No network calls.

1. STRUCT-RP (D3) against CORRELATION-HRP, net Sharpe contrast, both
   discovery methods, all 4 windows.
2. STRUCT-RP against SKELETON-HRP on DYNOTEARS graphs (the benchmark of the
   second SPA family), net Sharpe contrast, both methods, all 4 windows.
3. Annualised mean daily return, volatility and Sharpe of CORRELATION-HRP,
   SKELETON-HRP and STRUCT-RP at every window.
4. How much of STRUCT-RP's extra mean return over CORRELATION-HRP comes from
   its extra volatility. With mean = Sharpe x vol, the excess mean splits
   exactly into SR_corr * (vol_d3 - vol_corr), the return CORRELATION-HRP
   would earn on the extra volatility, plus (SR_d3 - SR_corr) * vol_d3, the
   part due to the higher Sharpe ratio. The volatility share is the first
   term over the excess mean.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from pipeline.evaluation.metrics import annualised_sharpe
from scripts.collate_phase_ii import _contrast, _load_returns

OUT = Path(__file__).resolve().parent
WINDOWS = (189, 252, 378, 504)
METHODS = ("dynotears", "varlingam")


def _levels(r: pd.Series) -> dict:
    r = r.dropna()
    return {
        "ann_mean": float(r.mean() * 252),
        "ann_vol": float(r.std(ddof=0) * np.sqrt(252)),
        "sharpe": annualised_sharpe(r),
    }


def main() -> None:
    out: dict = {"d3_vs_corr": [], "d3_vs_dyno_d0": [], "levels": [], "vol_share": []}

    for m in METHODS:
        for w in WINDOWS:
            d3 = _load_returns(f"phase_ii_{m}_D3_w{w}")
            out["d3_vs_corr"].append(
                _contrast("D3-CORR", d3, _load_returns(f"phase_ii_corr_hrp_w{w}"), w, m))
            out["d3_vs_dyno_d0"].append(
                _contrast("D3-DYNO_D0", d3, _load_returns(f"phase_ii_dynotears_D0_w{w}"), w, m))

    for w in WINDOWS:
        corr = _levels(_load_returns(f"phase_ii_corr_hrp_w{w}"))
        out["levels"].append({"config": "CORR-HRP", "window": w, **corr})
        out["levels"].append({"config": "dynotears-D0", "window": w,
                              **_levels(_load_returns(f"phase_ii_dynotears_D0_w{w}"))})
        for m in METHODS:
            d3 = _levels(_load_returns(f"phase_ii_{m}_D3_w{w}"))
            out["levels"].append({"config": f"{m}-D3", "window": w, **d3})
            excess = d3["ann_mean"] - corr["ann_mean"]
            from_vol = corr["sharpe"] * (d3["ann_vol"] - corr["ann_vol"])
            from_sharpe = (d3["sharpe"] - corr["sharpe"]) * d3["ann_vol"]
            out["vol_share"].append({
                "method": m, "window": w,
                "excess_mean": excess,
                "from_vol": from_vol,
                "from_sharpe": from_sharpe,
                "vol_share": from_vol / excess,
            })

    pd.set_option("display.width", 200)
    for key in out:
        print(f"\n{key}")
        print(pd.DataFrame(out[key]).round(4).to_string(index=False))

    shares = [r["vol_share"] for r in out["vol_share"] if r["window"] in (189, 378, 504)]
    print(f"\nvol share at the windows where family (i) rejects (189, 378, 504): "
          f"{min(shares):.1%} to {max(shares):.1%}")
    for key, label in (("d3_vs_corr", "CORR-HRP"), ("d3_vs_dyno_d0", "DYNOTEARS SKELETON-HRP")):
        d = [r["delta_sharpe"] for r in out[key]]
        p = [r["p_value"] for r in out[key]]
        print(f"D3 against {label}: {min(d):+.3f} to {max(d):+.3f}, min p {min(p):.4f}")

    (OUT / "struct_rp_numbers.json").write_text(json.dumps(out, indent=2, default=float))


if __name__ == "__main__":
    sys.exit(main())
