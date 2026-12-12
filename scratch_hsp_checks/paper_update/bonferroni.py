"""Bonferroni correction across every pairwise Sharpe-ratio contrast in the paper.

Run from the repo root on main, after paper_numbers.py and struct_rp_numbers.py:

    .venv/bin/python -m scratch_hsp_checks.paper_update.bonferroni \
        > scratch_hsp_checks/paper_update/bonferroni.out

It only reads saved p-values (no bootstrap, no network calls) and writes
bonferroni.json next to this file.

The family is every pairwise net-Sharpe contrast the paper reports a
p-value for:
  - results/phase_ii_contrasts.csv: the second-phase contrasts, the
    first-phase SKELETON-HRP against HSP and best-STRUCT-RP against causal HSP
    contrasts, the HERC contrasts and ridge-Granger STRUCT-RP against DYNOTEARS;
  - results/j4a_k_sensitivity.csv: causal HSP against standard HSP at each
    driver count;
  - results/j4b_alpha_gamma.csv: the alpha/gamma sweep of causal HSP;
  - paper_numbers.json: ridge-Granger SEMCOV-HRP against DYNOTEARS;
  - struct_rp_numbers.json: STRUCT-RP against CORRELATION-HRP, and VARLiNGAM
    STRUCT-RP against DYNOTEARS SKELETON-HRP. The DYNOTEARS rows of the latter
    are the D3-D0 contrasts already in phase_ii_contrasts.csv; the script
    checks that and counts them once.

A contrast survives if its p-value is below ALPHA / m, where m is the size of
the family.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parents[1] / "results"
ALPHA = 0.05


def _family() -> pd.DataFrame:
    rows: list[dict] = []

    c = pd.read_csv(RESULTS / "phase_ii_contrasts.csv")
    rows += [{"source": "phase_ii_contrasts", "contrast": r.contrast, "method": r.method,
              "window": int(r.window), "p_value": float(r.p_value)} for r in c.itertuples()]

    k = pd.read_csv(RESULTS / "j4a_k_sensitivity.csv")
    rows += [{"source": "k_sweep", "contrast": f"V1-V0 K={int(r.K)}", "method": "",
              "window": int(r.window), "p_value": float(r.p_value)} for r in k.itertuples()]

    g = pd.read_csv(RESULTS / "j4b_alpha_gamma.csv")
    rows += [{"source": "alpha_gamma", "contrast": f"V2-V1 alpha={r.alpha} gamma={r.gamma}",
              "method": "", "window": 252, "p_value": float(r.p_value)} for r in g.itertuples()]

    gr = json.loads((HERE / "paper_numbers.json").read_text())["granger"]
    rows.append({"source": "paper_numbers", "contrast": gr["contrast"], "method": gr["method"],
                 "window": int(gr["window"]), "p_value": float(gr["p_value"])})

    s = json.loads((HERE / "struct_rp_numbers.json").read_text())
    rows += [{"source": "struct_rp", "contrast": r["contrast"], "method": r["method"],
              "window": int(r["window"]), "p_value": float(r["p_value"])}
             for r in s["d3_vs_corr"]]
    d3_d0 = c[(c.contrast == "D3-D0") & (c.method == "dynotears")].set_index("window").p_value
    for r in s["d3_vs_dyno_d0"]:
        if r["method"] == "dynotears":
            # Same contrast as phase_ii_contrasts D3-D0 on DYNOTEARS: count it once.
            assert abs(d3_d0[r["window"]] - r["p_value"]) < 1e-9, (r, d3_d0)
            continue
        rows.append({"source": "struct_rp", "contrast": r["contrast"], "method": r["method"],
                     "window": int(r["window"]), "p_value": float(r["p_value"])})

    return pd.DataFrame(rows).sort_values("p_value", kind="stable").reset_index(drop=True)


def main() -> None:
    fam = _family()
    m = len(fam)
    threshold = ALPHA / m
    fam["p_bonferroni"] = (fam.p_value * m).clip(upper=1.0)
    survivors = fam[fam.p_value < threshold]
    p_min = float(fam.p_value.iloc[0])
    # Largest family in which the smallest p-value would still survive.
    m_max = math.ceil(ALPHA / p_min) - 1

    k = fam[fam.source == "k_sweep"]
    k_survivors = k[k.p_value < ALPHA / len(k)]

    pd.set_option("display.width", 200)
    print("contrasts by source:")
    print(fam.source.value_counts().to_string())
    print(f"\nfamily size m = {m}, alpha = {ALPHA}, corrected threshold = {threshold:.6f}")
    print(f"contrasts below the threshold: {len(survivors)}")
    print(f"smallest p-value: {p_min} ({fam.contrast.iloc[0]}, {fam.window.iloc[0]} days)")
    print(f"it would survive in any family of at most {m_max} contrasts")
    print(f"within the {len(k)} driver-count contrasts alone, survivors: "
          f"{k_survivors[['contrast', 'window', 'p_value']].to_dict('records')}")
    print("\nten smallest p-values:")
    print(fam.head(10).to_string(index=False))

    (HERE / "bonferroni.json").write_text(json.dumps({
        "alpha": ALPHA,
        "m": m,
        "threshold": threshold,
        "n_survivors": len(survivors),
        "p_min": p_min,
        "p_min_contrast": fam.iloc[0][["source", "contrast", "method", "window"]].to_dict(),
        "max_family_in_which_p_min_survives": m_max,
        "k_sweep_survivors": k_survivors[["contrast", "window", "p_value"]].to_dict("records"),
        "family": fam.to_dict("records"),
    }, indent=2, default=float))


if __name__ == "__main__":
    sys.exit(main())
