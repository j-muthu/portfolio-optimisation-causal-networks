"""Collect everything the report needs from the replays and downstream
outputs. Read-only except for report_*.csv / report.json in this folder."""
from __future__ import annotations

import glob
import json
import pickle
import re
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent
ROOT = OUT.parent
import sys; sys.path.insert(0, str(ROOT))
SUB = Path("/Users/joshmuthu/arxiv/portfolio-optimisation-causal-networks/submission")
REP: dict = {}


def macros(path: Path) -> dict[str, str]:
    d = {}
    for line in path.read_text().splitlines():
        m = re.match(r"\\newcommand\{\\(\w+)\}\{(.*)\}\s*$", line.strip())
        if m:
            d[m.group(1)] = m.group(2)
    return d


def bt(path: Path):
    with path.open("rb") as fh:
        return pickle.load(fh)["backtest"]


# a. nearestPD check and sanity check ----------------------------------------
summ = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(str(OUT / "summary_*.csv")))])
off, pub = summ[summ["mode"] == "off"], summ[summ["mode"] == "published"]
seeds = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(str(OUT / "seed_audit_[0-9]*.csv")))])
REP["sanity"] = {
    "n_configs": int(off.tag.nunique()),
    "off_max_abs_dw_vs_stored": float(off.vs_stored_max_abs_dw.max()),
    "off_max_abs_dsharpe_vs_stored": float((off.sharpe - off.sharpe_stored).abs().max()),
    "off_ffnn_trained": int(off.d_ffnn_trained.sum()), "disc_misses": int(summ.d_disc_miss.sum()),
    "pub_selection_changes": int(pub.n_rebalances_selection_differs_from_off.sum()),
    "pub_ffnn_trained": int(pub.d_ffnn_trained.sum()),
    "seeds_n": int(seeds.seed.nunique()),
    "seeds_off_max_abs_dw_vs_stored": float(seeds[seeds["mode"] == "off"].vs_stored_max_abs_dw.max()),
    "seeds_off_max_abs_dsharpe": float((seeds[seeds["mode"] == "off"].sharpe
                                        - seeds[seeds["mode"] == "off"].sharpe_stored).abs().max()),
}
REP["nearestPD_check"] = {
    "max_abs_B_diff_float32": float(pub.check_max_abs_B_diff_float32.max()),
    "max_abs_B_diff_float64": float(pub.check_max_abs_B_diff_float64.max()),
    "max_iterations": int(pub.check_max_nearestPD_iters.max()),
    "configs_with_weight_change": pub.loc[pub.check_n_rebalances_w_differ > 0,
                                          ["tag", "check_n_rebalances_w_differ",
                                           "check_max_abs_w_diff_nearestPD_vs_nearest_psd"]]
    .to_dict("records"),
}

# b. configuration table -----------------------------------------------------
tab = off[["tag", "sharpe_stored"]].merge(pub[["tag", "sharpe"]], on="tag")
tab["delta"] = tab.sharpe - tab.sharpe_stored
tab.to_csv(OUT / "report_sharpe_table.csv", index=False)
REP["v0prime_unchanged"] = {
    w: float(bt(ROOT / "results" / f"phase_i_v0prime_w{w}" / "closed_loop.pkl").nav_net.iloc[-1])
    for w in (252, 504)}

# closed-loop vs open-loop weights, every V2 configuration vs its V1 -----------
def weights(tag, mode="published"):
    return {pd.Timestamp(r.rebalance_date): r.weights
            for r in bt(OUT / "runs" / tag / mode / "closed_loop.pkl").rebalances}


eq = {}
for v2, v1 in ([(f"phase_i_v2_w252_a{a}_g{g}", "phase_i_v1_w252") for a in (0.4, 0.6, 0.8)
                for g in (0.1, 0.3, 0.5)]
               + [("phase_i_v2_w252", "phase_i_v1_w252"), ("phase_i_v2_w504", "phase_i_v1_w504"),
                  ("phase_i_v2_varlingam_w252", "phase_i_v1_varlingam_w252"),
                  ("phase_i_v2_varlingam_w504", "phase_i_v1_varlingam_w504")]):
    a, b = weights(v2), weights(v1)
    eq[v2] = float(max((a[t] - b[t].reindex(a[t].index)).abs().max() for t in a))
REP["closed_vs_open_max_abs_dw_published"] = eq

# c. j4, macros ----------------------------------------------------------------
j4 = {t: pd.read_csv(OUT / f"results_{t}" / "j4a_k_sensitivity.csv") for t in ("off", "published")}
j4c = pd.read_csv(ROOT / "results" / "j4a_k_sensitivity.csv")
REP["j4a_off_equals_committed"] = bool(np.allclose(j4["off"].select_dtypes(float),
                                                   j4c.select_dtypes(float)))
m = j4c.merge(j4["published"], on=["window", "K"], suffixes=("_old", "_new"))
m.to_csv(OUT / "report_j4a.csv", index=False)
j4b = {t: pd.read_csv(OUT / f"results_{t}" / "j4b_alpha_gamma.csv") for t in ("off", "published")}
REP["j4b_published"] = j4b["published"].to_dict("records")

sub = macros(SUB / "_generated" / "robust_stats.tex")
mo, mp = macros(OUT / "gen_off" / "robust_stats.tex"), macros(OUT / "gen_published" / "robust_stats.tex")
REP["macros_off_vs_submission"] = {k: (sub.get(k), mo.get(k)) for k in sorted(set(sub) | set(mo))
                                   if sub.get(k) != mo.get(k)}
diff = [{"macro": k, "submission": sub.get(k), "published": mp.get(k)}
        for k in sub if sub.get(k) != mp.get(k)]
pd.DataFrame(diff).to_csv(OUT / "report_macro_diff.csv", index=False)
REP["macro_diff"] = diff

rs = pd.read_csv(OUT / "results_published" / "robust_stats_phase_ii.csv")
rs0 = pd.read_csv(ROOT / "results" / "robust_stats_phase_ii.csv")
corr = float(rs.loc[rs.config == "CORR-HRP_w252", "dsr"].iloc[0])
REP["dsr"] = {"n_ge_0.95": int((rs.dsr >= 0.95).sum()), "max": float(rs.dsr.max()),
              "argmax": rs.loc[rs.dsr.idxmax(), "config"], "corr_w252": corr,
              "corr_rank": int((rs.dsr > corr).sum()) + 1,
              "spread_best_minus_corr": float(rs.dsr.max() - corr),
              "old_max": float(rs0.dsr.max()), "old_argmax": rs0.loc[rs0.dsr.idxmax(), "config"],
              "old_corr_w252": float(rs0.loc[rs0.config == "CORR-HRP_w252", "dsr"].iloc[0])}
inm = rs[rs.in_mcs90.astype(str).isin(["True", "False"])]
REP["mcs"] = {"in": inm.loc[inm.in_mcs90.astype(str) == "True", "config"].tolist(),
              "out": inm.loc[inm.in_mcs90.astype(str) == "False", "config"].tolist(),
              "sharpe_span": [float(inm.sharpe_ann.min()), float(inm.sharpe_ann.max())]}
phase1 = rs[rs.config.str.startswith(("V0", "V1", "V2"))][["config", "sharpe_ann", "dsr"]]
REP["phase_i_in_robust_table"] = phase1.sort_values("config").to_dict("records")

(OUT / "report.json").write_text(json.dumps(REP, indent=2, default=str))
print(json.dumps(REP, indent=2, default=str))
print(tab.to_string(index=False))
print(m.to_string(index=False))
