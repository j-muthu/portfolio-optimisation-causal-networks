"""Compare the log-return (current) and simple-return (corrected) tracks.

Reads only scratch_hsp_checks/logret/ outputs, the committed results/*.csv
(read-only) and the paper's submission/_generated/*.tex (read-only).
Writes:
  harness_check.json             log track vs committed outputs
  sharpe_current_vs_corrected.csv
  contrasts_current_vs_corrected.csv
  macros_current_vs_corrected.csv
  statements.csv                 each abstract / Section 5 claim, both tracks
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[2]
PROJ = ROOT / "scratch_hsp_projection"
SUB = Path("/Users/joshmuthu/arxiv/portfolio-optimisation-causal-networks/submission")
W4 = (189, 252, 378, 504)


def macros(path: Path) -> dict[str, str]:
    out = {}
    for line in path.read_text().splitlines():
        m = re.match(r"\\newcommand\{\\(\w+)\}\{(.*)\}\s*$", line.strip())
        if m:
            out[m.group(1)] = m.group(2)
    return out


def frames_equal(a: pd.DataFrame, b: pd.DataFrame) -> bool:
    if list(a.columns) != list(b.columns) or len(a) != len(b):
        return False
    if "config" in a.columns:   # robust_stats sorts by Sharpe; ties may swap rows
        a = a.sort_values("config").reset_index(drop=True)
        b = b.sort_values("config").reset_index(drop=True)
    for c in a.columns:
        x, y = a[c], b[c]
        if pd.api.types.is_numeric_dtype(x):
            if not np.allclose(x.to_numpy(float), y.to_numpy(float), rtol=0, atol=1e-12,
                               equal_nan=True):
                return False
        elif not (x.fillna("").astype(str) == y.fillna("").astype(str)).all():
            return False
    return True


# ---------------------------------------------------------------------------
# 0. Harness check: the log track = committed Phase II + published-step HSP.
check = {}
HSP_ROWS = ("V0", "V1-DYNOTEARS", "V1-VARLiNGAM")
mc, ml = pd.read_csv(ROOT / "results" / "phase_ii_matrix.csv"), pd.read_csv(OUT / "results_log" / "phase_ii_matrix.csv")
keep = lambda m: m[~((m.method == "phase_i") & m.allocator.isin(HSP_ROWS))].reset_index(drop=True)
check["phase_ii_matrix.csv (rows other than HSP)"] = frames_equal(keep(mc), keep(ml))
cc_, cl_ = pd.read_csv(ROOT / "results" / "phase_ii_contrasts.csv"), pd.read_csv(OUT / "results_log" / "phase_ii_contrasts.csv")
keepc = lambda c: c[~(c.contrast.str.contains("V0$") | c.contrast.str.contains("-V1$"))].reset_index(drop=True)
check["phase_ii_contrasts.csv (contrasts not involving V0 or V1)"] = frames_equal(keepc(cc_), keepc(cl_))
check["robust_stats_phase_ii.csv == HSP-rerun output"] = frames_equal(
    pd.read_csv(PROJ / "results_published" / "robust_stats_phase_ii.csv"),
    pd.read_csv(OUT / "results_log" / "robust_stats_phase_ii.csv"))
for name in ("oos_slice.csv", "oos_contrasts.csv"):
    check[name] = frames_equal(pd.read_csv(ROOT / "results" / name), pd.read_csv(OUT / "results_log" / name))
ref, mine = macros(PROJ / "gen_published" / "robust_stats.tex"), macros(OUT / "gen_log" / "robust_stats.tex")
check["robust_stats.tex == HSP-rerun output"] = {k: (ref.get(k), mine.get(k)) for k in sorted(set(ref) | set(mine)) if ref.get(k) != mine.get(k)} or True
sub, mine = macros(SUB / "_generated" / "oos_stats.tex"), macros(OUT / "gen_log" / "oos_stats.tex")
check["oos_stats.tex == submission"] = {k: (sub.get(k), mine.get(k)) for k in sorted(set(sub) | set(mine)) if sub.get(k) != mine.get(k)} or True
(OUT / "harness_check.json").write_text(json.dumps(check, indent=2, default=str))

# 1. Sharpe levels, current vs corrected, every bundle.
pb = pd.read_csv(OUT / "per_bundle_sharpe.csv")
mat = {t: pd.read_csv(OUT / f"results_{t}" / "phase_ii_matrix.csv") for t in ("log", "simple")}
pb.to_csv(OUT / "sharpe_current_vs_corrected.csv", index=False)
S = {("log", r.tag): r.sharpe_current for r in pb.itertuples()}
S.update({("simple", r.tag): r.sharpe_simple for r in pb.itertuples()})

# ---------------------------------------------------------------------------
# 2. Contrasts.
C = {t: pd.read_csv(OUT / f"results_{t}" / "phase_ii_contrasts.csv") for t in ("log", "simple")}
cc = C["log"].merge(C["simple"], on=["contrast", "method", "window"],
                    suffixes=("_current", "_corrected"), how="outer")
cc.to_csv(OUT / "contrasts_current_vs_corrected.csv", index=False)
OC = {t: pd.read_csv(OUT / f"results_{t}" / "oos_contrasts.csv") for t in ("log", "simple")}

M = {t: macros(OUT / f"gen_{t}" / "robust_stats.tex") for t in ("log", "simple")}
MO = {t: macros(OUT / f"gen_{t}" / "oos_stats.tex") for t in ("log", "simple")}
mm = pd.DataFrame([{"macro": k, "current": M["log"].get(k), "corrected": M["simple"].get(k)}
                   for k in M["log"]] +
                  [{"macro": k, "current": MO["log"].get(k), "corrected": MO["simple"].get(k)}
                   for k in MO["log"]])
mm.to_csv(OUT / "macros_current_vs_corrected.csv", index=False)
RS = {t: pd.read_csv(OUT / f"results_{t}" / "robust_stats_phase_ii.csv") for t in ("log", "simple")}


def tag(method: str, a: str, w: int) -> str:
    if a == "CORR":
        return f"phase_ii_corr_hrp_w{w}"
    if a in ("EW", "IVP"):
        return f"phase_ii_{a.lower()}_w{w}"
    if a == "HERCC":
        return f"phase_ii_herc_corr_w{w}"
    return f"phase_ii_{method}_{a}_w{w}"


def sh(t, method, a, w):
    return S[(t, tag(method, a, w))]


def con(t, name, method, w):
    df = C[t]
    row = df[(df.contrast == name) & (df.method == method) & (df.window == w)]
    if row.empty:
        return (np.nan, np.nan)
    return float(row.delta_sharpe.iloc[0]), float(row.p_value.iloc[0])


def fmt(x, nd=3):
    return "nan" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:+.{nd}f}"


def deltas(t, name, method="dynotears"):
    return [con(t, name, method, w) for w in W4]


def dstr(t, name, method="dynotears"):
    return ", ".join(f"{d:+.3f} (p={p:.3f})" for d, p in deltas(t, name, method))


rows = []


def claim(line, text, f):
    """f(track) -> (holds: bool, evidence: str)."""
    out = {"line": line, "claim": text}
    for t, lab in (("log", "current"), ("simple", "corrected")):
        holds, ev = f(t)
        out[f"{lab}_holds"] = holds
        out[f"{lab}_evidence"] = ev
    out["changes"] = out["current_holds"] != out["corrected_holds"]
    rows.append(out)


REPORTED = ("D0", "D0s", "D1", "D2", "D2s")
ORIENT = ("D1", "D2", "D2s")


def spa_vals(t, pre: bool):
    keys = [f"rsSpa{fam}{w}{'Pre' if pre else ''}" for fam in ("Skel", "Dir")
            for w in ("Wone", "Wtwo", "Wthree", "Wfive", "Pooled")]
    return {k: float(M[t][k]) for k in keys}


# --- Abstract (line 74) and their Section 5 counterparts -------------------
claim("74, 738, 1047", "A causal DAG does not improve Sharpe: no DYNOTEARS total contrast (SEMCOV-HRP or TOPO-SEMCOV-HRP minus CORRELATION-HRP) is significant",
      lambda t: (all(p >= 0.05 for a in ("D1-CORR", "D2s-CORR") for _, p in deltas(t, a)),
                 "D1-CORR " + dstr(t, "D1-CORR") + "; D2s-CORR " + dstr(t, "D2s-CORR")))


def shorter_longer(t):
    short = [(m, a, w, sh(t, m, a, w) - sh(t, "", "CORR", w))
             for m in ("dynotears", "varlingam") for a in REPORTED for w in (189, 252)]
    longer_any = {w: any(sh(t, m, a, w) >= sh(t, "", "CORR", w)
                         for m in ("dynotears", "varlingam") for a in REPORTED)
                  for w in (378, 504)}
    holds = all(d < 0 for *_, d in short) and all(longer_any.values())
    ev = (f"short windows: max(graph - CORR) = {max(d for *_, d in short):+.3f}; "
          f"longer windows some graph-fed >= CORR: {longer_any}")
    return holds, ev


claim("74, 736", "CORRELATION-HRP beats every graph-fed allocator (5 reported, both methods) at 189 and 252 days, but not at 378 and 504", shorter_longer)


def skel_orient(t):
    sk = deltas(t, "D0-CORR")
    orient = deltas(t, "D1-D0")
    holds = all(d < 0 for d, _ in sk) and all(d > 0 for d, _ in orient)
    return holds, "D0-CORR " + dstr(t, "D0-CORR") + "; D1-D0 " + dstr(t, "D1-D0")


claim("74, 759-761, 831, 1047", "Skeleton effect negative at every window; orientation effect (SEMCOV-HRP - SKELETON-HRP) positive at every window", skel_orient)


def defactor(t):
    d = [con(t, "D1-D0df", "dynotears", w)[0] for w in W4]
    return all(abs(x) <= 0.011 for x in d), "D1-D0df " + ", ".join(f"{x:+.3f}" for x in d)


claim("74, 845-847, 1049", "De-factored control reproduces SEMCOV-HRP: D1 - D0df within [-0.011, +0.001] at all windows", defactor)


def spa_none(t):
    v = {**spa_vals(t, True), **spa_vals(t, False)}
    return all(x >= 0.05 for x in v.values()), "min SPA p = " + f"{min(v.values()):.3f} ({min(v, key=v.get)})"


claim("74, 743-745, 764, 939, 942-945, 1023, 1048", "No SPA test rejects (all 20 Table 3 p-values >= 0.05)", spa_none)

# --- Section 5.2 -----------------------------------------------------------
claim("732", "SEMCOV-HRP - CORRELATION-HRP signs are -, -, +, + across 189/252/378/504 with p in 0.36-0.82",
      lambda t: ([np.sign(d) for d, _ in deltas(t, "D1-CORR")] == [-1, -1, 1, 1]
                 and min(p for _, p in deltas(t, "D1-CORR")) >= 0.05, dstr(t, "D1-CORR")))
claim("733", "TOPO-SEMCOV-HRP - CORRELATION-HRP signs are -, -, +, + with p in 0.25-0.87",
      lambda t: ([np.sign(d) for d, _ in deltas(t, "D2s-CORR")] == [-1, -1, 1, 1]
                 and min(p for _, p in deltas(t, "D2s-CORR")) >= 0.05, dstr(t, "D2s-CORR")))


def counts(t):
    dy = [(a, w) for a in REPORTED for w in W4
          if sh(t, "dynotears", a, w) - sh(t, "", "CORR", w) > 0]
    va = [(a, w) for a in REPORTED for w in W4
          if sh(t, "varlingam", a, w) - sh(t, "", "CORR", w) > 0]
    holds = len(dy) == 6 and all(w in (378, 504) for _, w in dy) and len(va) == 1
    return holds, f"DYNOTEARS positive {len(dy)}/20 {dy}; VARLiNGAM positive {len(va)}/20 {va}"


claim("734-735", "6 of 20 DYNOTEARS graph-fed minus CORR comparisons positive, all at 378/504; 1 of 20 VARLiNGAM", counts)


def dyno_short_sig(t):
    ps = {(a, w): con(t, a, "dynotears", w) for a in ("D0-CORR", "D1-CORR", "D2s-CORR") for w in W4}
    v189, v252 = con(t, "D1-CORR", "varlingam", 189), con(t, "D1-CORR", "varlingam", 252)
    holds = all(p >= 0.05 for _, p in ps.values()) and v189[1] < 0.05 and v252[1] < 0.05 \
        and v189[0] < 0 and v252[0] < 0
    closest = min(ps.items(), key=lambda kv: kv[1][1])
    return holds, (f"DYNO min p {closest[0]} {closest[1][0]:+.3f} p={closest[1][1]:.3f}; "
                   f"VARL D1-CORR 189 {v189[0]:+.3f} p={v189[1]:.3f}, 252 {v252[0]:+.3f} p={v252[1]:.3f}")


claim("738", "No DYNOTEARS shortfall vs CORR significant (closest D0-CORR 252, p=0.056); VARLiNGAM SEMCOV-HRP short of CORR at 189 (p=0.036) and 252 (p=0.046)", dyno_short_sig)

# --- Section 5.3 -----------------------------------------------------------
claim("762", "All 12 DYNOTEARS orientation-aware (D1, D2, D2s) minus SKELETON-HRP are >= 0 to 3 dp",
      lambda t: (all(round(con(t, f"{a}-D0", "dynotears", w)[0], 3) >= 0 for a in ORIENT for w in W4),
                 "min = " + f"{min(con(t, f'{a}-D0', 'dynotears', w)[0] for a in ORIENT for w in W4):+.4f}"))
claim("763, 1007", "No decomposition contrast (Table 2) is significant; smallest p among the 12 DYNOTEARS orientation differences is 0.051",
      lambda t: (all(con(t, n, "dynotears", w)[1] >= 0.05 for n in ("D0-CORR", "D1-D0", "D2s-D0", "D1-CORR", "D2s-CORR") for w in W4)
                 and min(con(t, f"{a}-D0", "dynotears", w)[1] for a in ORIENT for w in W4) >= 0.05,
                 "min p orientation = " + f"{min(con(t, f'{a}-D0', 'dynotears', w)[1] for a in ORIENT for w in W4):.3f}; "
                 "min p Table 2 = " + f"{min(con(t, n, 'dynotears', w)[1] for n in ('D0-CORR', 'D1-D0', 'D2s-D0', 'D1-CORR', 'D2s-CORR') for w in W4):.3f}"))


def undir(t):
    s = [sh(t, "dynotears", "D0s", w) - sh(t, "", "CORR", w) for w in W4]
    o1 = [con(t, "D1-D0", "dynotears", w)[0] - con(t, "D0s-D0", "dynotears", w)[0] for w in W4]
    o2 = [con(t, "D2s-D0", "dynotears", w)[0] - con(t, "D0s-D0", "dynotears", w)[0] for w in W4]
    d0s_d0 = [con(t, "D0s-D0", "dynotears", w) for w in W4]
    holds = ([np.sign(x) for x in s] == [-1, -1, 1, 1] and all(x > 0 for x in o1 + o2)
             and all(d > 0 for d, _ in d0s_d0[2:]))
    return holds, ("D0s-CORR " + ", ".join(f"{x:+.3f}" for x in s) + "; D1-D0s " +
                   ", ".join(f"{x:+.3f}" for x in o1) + "; D2s-D0s " + ", ".join(f"{x:+.3f}" for x in o2) +
                   "; D0s-D0 " + ", ".join(f"{d:+.3f} (p={p:.2f})" for d, p in d0s_d0))


claim("766-769", "UNDIRECTED-HRP: skeleton -, -, +, +; orientation over it positive everywhere; it beats SKELETON-HRP at 378/504", undir)


def lw(t):
    below = [sh(t, "dynotears", "D0lw", w) < sh(t, "dynotears", "D0", w) for w in W4]
    gap = [con(t, "D1-D0lw", "dynotears", w)[0] for w in W4]
    return all(below) and all(g > 0 for g in gap), (f"D0lw<D0 {below}; D1-D0lw " +
                                                    ", ".join(f"{g:+.3f}" for g in gap))


claim("841-844", "Ledoit-Wolf control below SKELETON-HRP at every window; SEMCOV-HRP beats it by +0.016 to +0.040", lw)


def granger(t):
    d2, d0, d1 = (S[(t, f"phase_ii_granger_{a}_w252")] for a in ("D2", "D0", "D1"))
    g = con(t, "GRANGER-DYNO@D1", "granger", 252)
    return (d2 > d0 > d1), f"GRAN D2 {d2:.3f}, D0 {d0:.3f}, D1 {d1:.3f}; GRAN-DYNO@D1 {g[0]:+.3f} p={g[1]:.2f}"


claim("852, 897", "Ridge-Granger: TOPO-HRP > SKELETON-HRP > SEMCOV-HRP (0.393 > 0.386 > 0.352)", granger)


def pcorr(t):
    vs_d0 = [con(t, "D0pc-D0", "dynotears", w) for w in W4]
    vs_c = [con(t, "D0pc-CORR", "dynotears", w) for w in W4]
    holds = all(p >= 0.05 for _, p in vs_d0) and all(d < 0 for d, _ in vs_c)
    return holds, ("D0pc-D0 " + ", ".join(f"{d:+.3f} (p={p:.3f})" for d, p in vs_d0) +
                   "; D0pc-CORR " + ", ".join(f"{d:+.3f} (p={p:.3f})" for d, p in vs_c))


claim("864-871", "PCORR-HRP matches SKELETON-HRP (no significant difference) and is below CORRELATION-HRP at all 4 windows", pcorr)


def tau(t):
    d2 = [S[(t, "phase_ii_dynotears_D2_w252")]] + [S[(t, f"phase_ii_dynotears_D2_w252_tau{x}")] for x in ("0.01", "0.05", "0.1")]
    d0 = [S[(t, "phase_ii_dynotears_D0_w252")]] + [S[(t, f"phase_ii_dynotears_D0_w252_tau{x}")] for x in ("0.01", "0.05", "0.1")]
    return (d2[-1] > d2[0] and d0[-1] < d0[0] and min(d0) == d0[2]), \
        "TOPO-HRP tau 0..0.1: " + ", ".join(f"{x:.3f}" for x in d2) + "; SKELETON-HRP: " + ", ".join(f"{x:.3f}" for x in d0)


claim("877", "Tau sweep: TOPO-HRP rises 0.399->0.402; SKELETON-HRP falls 0.399->0.395, dipping at tau=0.05", tau)


def cost(t):
    def c(a, w, bps):
        suff = "" if bps == 5 else f"_cost{bps}"
        return S[(t, f"phase_ii_dynotears_{a}_w{w}{suff}")]
    d1_504 = [c("D1", 504, b) - c("D0", 504, b) for b in (0, 5, 10, 20)]
    d2s_252 = [c("D2s", 252, b) - c("D0", 252, b) for b in (0, 5, 10, 20)]
    d2s_504 = [c("D2s", 504, b) - c("D0", 504, b) for b in (0, 5, 10, 20)]
    holds = d1_504[-1] > d1_504[0] and d2s_252[-1] < d2s_252[0] and all(x > 0 for x in d2s_504)
    f = lambda v: ", ".join(f"{x:+.3f}" for x in v)
    return holds, f"D1-D0 w504 (0/5/10/20 bps): {f(d1_504)}; D2s-D0 w252: {f(d2s_252)}; D2s-D0 w504: {f(d2s_504)}"


claim("881-887", "Cost sweep: D1-D0 at 504 rises with cost (+0.020 -> +0.023); D2s-D0 at 252 erodes (+0.008 -> +0.005); at 504 stays positive", cost)


def varl_orient(t):
    v = [con(t, f"{a}-D0", "varlingam", w)[0] for a in ORIENT for w in W4]
    return (sum(x > 0 for x in v) == 6 and abs(np.mean(v)) < 0.0005), \
        f"positive {sum(x > 0 for x in v)}/12, mean {np.mean(v):+.4f}"


claim("890-891", "VARLiNGAM orientation: 6 of 12 positive, mean 0.000", varl_orient)


def herc(t):
    h10 = [con(t, "HERC1-HERC0", "herc", w) for w in W4]
    h0c = [con(t, "HERC0-HERCC", "herc", w) for w in W4]
    holds = all(d > 0 for d, _ in h10) and all(d < 0 for d, _ in h0c) and \
        all(p >= 0.05 for _, p in h10 + h0c)
    return holds, ("HERC1-HERC0 " + ", ".join(f"{d:+.3f} (p={p:.2f})" for d, p in h10) +
                   "; HERC0-HERCC " + ", ".join(f"{d:+.3f} (p={p:.2f})" for d, p in h0c))


claim("903", "HERC: orientation positive and skeleton negative at every window, none significant", herc)

# --- Section 5.4 -----------------------------------------------------------
claim("911", "PSRs high (CORR, SKELETON, SEMCOV at 252)",
      lambda t: (all(float(M[t][k]) > 0.9 for k in ("rsCorrPSR", "rsVprimePSR", "rsDonePSR")),
                 ", ".join(f"{k}={M[t][k]}" for k in ("rsCorrPSR", "rsVprimePSR", "rsDonePSR"))))


def dsr(t):
    rs = RS[t]
    mx = rs.dsr.max()
    best = rs.loc[rs.dsr.idxmax(), "config"]
    corr = float(rs.loc[rs.config == "CORR-HRP_w252", "dsr"].iloc[0])
    n_pass = int((rs.dsr >= 0.95).sum())
    rank = int((rs.dsr > corr).sum()) + 1
    return (n_pass == 0 and mx - corr < 0.02), \
        f"n(DSR>=0.95)={n_pass}; max DSR {mx:.3f} ({best}); CORR-HRP_w252 DSR {corr:.3f} (rank {rank}/{len(rs)})"


claim("912", "No configuration reaches DSR 0.95; CORR-HRP 252 among the highest; spread best vs CORR < 0.02", dsr)


def spa_detail(t):
    v = spa_vals(t, False)
    first_min = min(v[f"rsSpaSkel{w}"] for w in ("Wone", "Wtwo", "Wthree", "Wfive"))
    dirw = {w: v[f"rsSpaDir{w}"] for w in ("Wone", "Wtwo", "Wthree", "Wfive")}
    holds = first_min == v["rsSpaSkelWfive"] and min(dirw, key=dirw.get) == "Wfive"
    return holds, f"narrowed (i) by window {[v[f'rsSpaSkel{w}'] for w in ('Wone','Wtwo','Wthree','Wfive')]}, pooled {v['rsSpaSkelPooled']}; (ii) {list(dirw.values())}, pooled {v['rsSpaDirPooled']}"


claim("943-945", "Family (i) minimum at 504 (never close); family (ii) closest at 504", spa_detail)


def mcs(t):
    m = M[t]
    return (m["rsMcsExcluded"] == "HSP as published"), \
        f"MCS keeps {m['rsMcsSize']}/{m['rsMcsUniverse']}; excluded: {m['rsMcsExcluded']}"


claim("947", "90% MCS keeps all but one 252-day strategy and excludes only V0 (HSP)", mcs)


def mcs_span(t):
    rs = RS[t]
    s = rs.loc[rs.in_mcs90.astype(str).isin(["True", "False"]), "sharpe_ann"]
    return (s.min() >= 0.345 and s.max() < 0.435), f"Sharpe span of MCS universe {s.min():.3f}-{s.max():.3f}"


claim("948", "MCS universe Sharpe ratios span 0.35-0.43", mcs_span)

# --- Section 5.5 (out of sample) ------------------------------------------


def oc(t, label, w):
    df = OC[t]
    row = df[(df.contrast == label) & (df.window == w)]
    return float(row.delta_sharpe.iloc[0]) if len(row) else np.nan


def oos(t):
    lab = {c: c for c in OC[t].contrast.unique()}
    orient = [oc(t, "orientation (D1-D0)", w) for w in W4]
    both = [oc(t, "D2s-D0", w) for w in W4]
    total = [oc(t, "total (D1-CORR)", w) for w in W4]
    skel = [oc(t, "skeleton (D0-CORR)", w) for w in W4]
    resid = [oc(t, "residual (D1-D0df)", w) for w in W4]
    holds = (all(x > 0 for x in orient + both + total)
             and [np.sign(x) for x in skel] == [1, 1, -1, 1]
             and all(abs(x) <= 0.006 for x in resid[1:]) and resid[0] < -0.05)
    f = lambda v: ", ".join(f"{x:+.3f}" for x in v)
    return holds, f"orient {f(orient)}; D2s-D0 {f(both)}; total {f(total)}; skeleton {f(skel)}; resid {f(resid)}"


claim("956-961", "OOS: orientation (D1, D2s) positive at all 4; total +0.096..+0.142; skeleton + + - +; D1-D0df within 0.006 at 252-504, -0.090 at 189", oos)

# --- Section 5.6 (caveats) -------------------------------------------------


def mde(t):
    m = M[t]
    return (float(m["rsContrastMDETotal"]) > 0.03 and float(m["rsContrastMDEOrient"]) > 0.03), \
        f"SE total {m['rsContrastSETotal']}, MDE total {m['rsContrastMDETotal']}; SE orient {m['rsContrastSEOrient']}, MDE orient {m['rsContrastMDEOrient']}"


claim("1001-1006", "MDEs much larger than observed effects", mde)


def sig_list(t):
    df = C[t][C[t].p_value < 0.05].sort_values(["method", "contrast", "window"])
    items = [f"{r.method[:4]} {r.contrast} w{r.window} {r.delta_sharpe:+.3f} (p={r.p_value:.3f})"
             for r in df.itertuples()]
    return None, "; ".join(items)


claim("1008", "List of uncorrected p<0.05 contrasts (compare lists)", sig_list)


def excluded(t):
    d = [sh(t, m, a, w) - sh(t, "", "CORR", w) for m in ("dynotears", "varlingam")
         for a in ("D3", "D4") for w in W4]
    return (sum(x < 0 for x in d) == 12), f"{sum(x < 0 for x in d)}/16 below CORR, range {min(d):+.3f} to {max(d):+.3f}"


claim("1024", "STRUCT-RP and COANCESTRY-HRP underperform CORR in 12 of 16 configs, -0.035 to +0.011", excluded)


def summary_1047(t):
    tot = [con(t, "D1-CORR", "dynotears", w)[0] for w in W4]
    sk = [con(t, "D0-CORR", "dynotears", w)[0] for w in W4]
    orr = [con(t, "D1-D0", "dynotears", w)[0] for w in W4]
    holds = ([np.sign(x) for x in tot] == [-1, -1, 1, 1] and int(np.argmin(sk)) == 1
             and int(np.argmax(orr)) == 3)
    return holds, (f"total {', '.join(f'{x:+.3f}' for x in tot)}; skeleton most negative at "
                   f"w{W4[int(np.argmin(sk))]}; orientation largest at w{W4[int(np.argmax(orr))]}")


claim("1047", "Total negative at 189/252, positive at 378/504; skeleton costs most at 252; orientations recover most at 504", summary_1047)

st = pd.DataFrame(rows)
st.to_csv(OUT / "statements.csv", index=False)
pd.set_option("display.width", 250, "display.max_colwidth", 200)
print(json.dumps(check, indent=2, default=str))
print(st[["line", "current_holds", "corrected_holds", "changes"]].to_string())
