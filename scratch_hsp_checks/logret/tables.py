"""Print the markdown tables for the report from compare.py's outputs."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent
pb = pd.read_csv(OUT / "per_bundle_sharpe.csv").set_index("tag")
W4 = (189, 252, 378, 504)

NAMES = {
    "CORR": "CORRELATION-HRP", "D0": "SKELETON-HRP", "D0s": "UNDIRECTED-HRP",
    "D1": "SEMCOV-HRP", "D2": "TOPO-HRP", "D2s": "TOPO-SEMCOV-HRP",
    "D3": "STRUCT-RP", "D4": "COANCESTRY-HRP", "D0lw": "LW-HRP",
    "D0df": "DEFACTORED-HRP", "D0pc": "PCORR-HRP", "EW": "Equal weight",
    "IVP": "Inverse variance", "HERCC": "CORRELATION-HERC", "HERC0": "SKELETON-HERC",
    "HERC1": "SEMCOV-HERC",
}


def tag(method, a, w):
    if a == "CORR":
        return f"phase_ii_corr_hrp_w{w}"
    if a in ("EW", "IVP"):
        return f"phase_ii_{a.lower()}_w{w}"
    if a == "HERCC":
        return f"phase_ii_herc_corr_w{w}"
    return f"phase_ii_{method}_{a}_w{w}"


def cell(t):
    if t not in pb.index:
        return "n/a"
    r = pb.loc[t]
    return f"{r.sharpe_log_stored:.3f} → {r.sharpe_simple:.3f}"


lines = ["| Allocator | Method | 189 | 252 | 378 | 504 |", "|---|---|---|---|---|---|"]
for a in ("CORR", "EW", "IVP"):
    lines.append(f"| {NAMES[a]} (`{a}`) | none | " + " | ".join(cell(tag('', a, w)) for w in W4) + " |")
for m, lab in (("dynotears", "DYNOTEARS"), ("varlingam", "VARLiNGAM")):
    for a in ("D0", "D0s", "D1", "D2", "D2s", "D3", "D4"):
        lines.append(f"| {NAMES[a]} (`{a}`) | {lab} | " + " | ".join(cell(tag(m, a, w)) for w in W4) + " |")
for a in ("D0lw", "D0df", "D0pc"):
    lines.append(f"| {NAMES[a]} (`{a}`) | DYNOTEARS | " + " | ".join(cell(tag('dynotears', a, w)) for w in W4) + " |")
for a in ("HERCC", "HERC0", "HERC1"):
    lines.append(f"| {NAMES[a]} (`{a}`) | {'none' if a == 'HERCC' else 'DYNOTEARS'} | " + " | ".join(cell(tag('dynotears', a, w)) for w in W4) + " |")
print("\n".join(lines))

print()
pi = {"V0 (HSP)": "phase_i_v0_w{w}", "V0′ (= DYNOTEARS D0)": "phase_i_v0prime_w{w}",
      "V1 DYNOTEARS": "phase_i_v1_w{w}", "V2 DYNOTEARS": "phase_i_v2_w{w}",
      "V1 VARLiNGAM": "phase_i_v1_varlingam_w{w}", "V2 VARLiNGAM": "phase_i_v2_varlingam_w{w}"}
print("| Phase I cell | 252 | 504 |\n|---|---|---|")
for k, s in pi.items():
    print(f"| {k} | {cell(s.format(w=252))} | {cell(s.format(w=504))} |")

print()
print("| Other cell | current → corrected |\n|---|---|")
for t in sorted(pb.index):
    if ("granger" in t or "_tau" in t or "_cost" in t):
        print(f"| `{t}` | {cell(t)} |")

# Rank changes among the 23 Phase II rows at each window
print()
for w in W4:
    tags = {f"{m[:4]}-{a}": tag(m, a, w) for m in ("dynotears", "varlingam")
            for a in ("D0", "D0s", "D1", "D2", "D2s", "D3", "D4")}
    tags.update({a: tag("", a, w) for a in ("CORR", "EW", "IVP")})
    tags.update({f"dyna-{a}": tag("dynotears", a, w) for a in ("D0lw", "D0df", "D0pc")})
    tags.update({a: tag("dynotears", a, w) for a in ("HERCC", "HERC0", "HERC1")})
    df = pd.DataFrame({k: pb.loc[v, ["sharpe_log_stored", "sharpe_simple"]] for k, v in tags.items()}).T
    df["rank_cur"] = df.sharpe_log_stored.rank(ascending=False).astype(int)
    df["rank_cor"] = df.sharpe_simple.rank(ascending=False).astype(int)
    df["uplift"] = df.sharpe_simple - df.sharpe_log_stored
    rho = df[["rank_cur", "rank_cor"]].corr(method="spearman").iloc[0, 1]
    top_cur = df.sort_values("rank_cur").index[:3].tolist()
    top_cor = df.sort_values("rank_cor").index[:3].tolist()
    print(f"w{w}: Spearman rank corr {rho:.3f}; top3 current {top_cur}; top3 corrected {top_cor}; "
          f"uplift range {df.uplift.min():+.3f} ({df.uplift.idxmin()}) to {df.uplift.max():+.3f} ({df.uplift.idxmax()})")
