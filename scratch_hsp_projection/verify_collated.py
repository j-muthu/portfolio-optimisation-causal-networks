"""Compare the regenerated tracked outputs (results/*.csv, final_report/_generated)
with the scratch simple-return track built from stored weights
(scratch_hsp_checks/logret/hsp_published/). They should agree everywhere
except where PCORR-HRP (D0pc) enters, whose arXiv v1 bundles no committed code
reproduces (15 of 215 rebalances differ)."""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SCR = ROOT / "scratch_hsp_checks" / "logret" / "hsp_published"


def macros(path: Path) -> dict[str, str]:
    d = {}
    for line in path.read_text().splitlines():
        m = re.match(r"\\newcommand\{\\(\w+)\}\{(.*)\}\s*$", line.strip())
        if m:
            d[m.group(1)] = m.group(2)
    return d


def cmp(name: str, keys: list[str], mask=None) -> None:
    a = pd.read_csv(ROOT / "results" / name)
    b = pd.read_csv(SCR / "results_simple" / name)
    m = a.merge(b, on=keys, suffixes=("_new", "_scr"), how="outer", indicator=True)
    if mask is not None:
        m = m[~mask(m)]
    num = [c[:-4] for c in m.columns if c.endswith("_new") and pd.api.types.is_numeric_dtype(m[c])]
    worst = {c: float(np.nanmax(np.abs(m[c + "_new"] - m[c + "_scr"]))) for c in num}
    print(f"{name}: rows {len(m)}, only-one-side {int((m._merge != 'both').sum())}, "
          f"max abs diff {max(worst.values()) if worst else 0:.3g} ({max(worst, key=worst.get) if worst else '-'})")


no_pc = lambda m: m.get("allocator", pd.Series("", index=m.index)).astype(str).eq("D0pc")
pc_con = lambda m: m.contrast.astype(str).str.contains("D0pc")
cmp("phase_ii_matrix.csv", ["method", "allocator", "window"], no_pc)
cmp("phase_ii_contrasts.csv", ["contrast", "method", "window"], pc_con)
cmp("oos_slice.csv", ["allocator", "window"])
cmp("oos_contrasts.csv", ["contrast", "window"])
cmp("seed_audit.csv", ["seed"])
cmp("robust_stats_phase_ii.csv", ["config"], lambda m: m.config.str.contains("D0pc"))
for name in ("robust_stats.tex", "oos_stats.tex"):
    a, b = macros(ROOT / "final_report" / "_generated" / name), macros(SCR / "gen_simple" / name)
    diff = {k: (b.get(k), a.get(k)) for k in sorted(set(a) | set(b)) if a.get(k) != b.get(k)}
    print(f"{name}: macros differing from the scratch simple track (scratch, committed): {diff or 'none'}")
