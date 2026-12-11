"""Downstream outputs for the published-clustering HSP replays, written to
scratch only.

For each track ("off" = committed clustering replayed, "published"):
  results_<track>/   one entry per results/<tag> bundle directory: the 39
                     first-phase HSP tags (and, if rerun, the 20 seed-audit
                     tags) point to runs/<tag>/<track>; every other tag is a
                     symlink to the untouched original. Input CSVs are copied,
                     never symlinked, so no script can write through to results/.
  then runs, with paths redirected into scratch:
    scripts.collate_j4                 -> results_<track>/j4a_k_sensitivity.csv, j4b_alpha_gamma.csv
    scripts.robust_stats --phase-ii    -> results_<track>/robust_stats_phase_ii.csv, gen_<track>/robust_stats.tex
    plot_phase_ii_figures.f4_seed      -> figures_<track>/phase_ii_seed.png (standard-HSP line = new V0 252)

Usage: python scratch_hsp_projection/downstream.py
"""
from __future__ import annotations

import contextlib
import inspect
import os
import pickle
import shutil
import socket
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
RESULTS = ROOT / "results"


def _blocked(*a, **k):
    raise RuntimeError("NETWORK BLOCKED")


socket.socket.connect = _blocked          # type: ignore[assignment]
socket.create_connection = _blocked       # type: ignore[assignment]

import scripts.collate_j4 as cj           # noqa: E402
import scripts.robust_stats as rs         # noqa: E402
import scripts.plot_phase_ii_figures as pf  # noqa: E402
from pipeline.evaluation.metrics import annualised_sharpe  # noqa: E402

HSP_TAGS = sorted(p.name for p in (OUT / "runs").iterdir()
                  if p.name.startswith("phase_i_") and (p / "published" / "closed_loop.pkl").exists())
SEED_TAGS = sorted(p.name for p in (OUT / "runs").iterdir()
                   if p.name.startswith("phase_ii_seed_audit")
                   and (p / "published" / "closed_loop.pkl").exists())


def seed_csv(track: str) -> Path | None:
    """seed_audit.csv in run_seed_audit.py's format (its _metrics, ddof=1),
    from the replayed seed bundles, if all 20 are present."""
    import numpy as np
    seeds = sorted(int(t.rsplit("_s", 1)[1]) for t in SEED_TAGS)
    if seeds != list(range(20)):
        return None
    rows = []
    for s in seeds:
        nav = pickle.load((OUT / "runs" / f"phase_ii_seed_audit_v1_w252_s{s}" / track
                           / "closed_loop.pkl").open("rb"))["backtest"].nav_net
        r = nav.pct_change().dropna()
        years = (nav.index[-1] - nav.index[0]).days / 365.25
        rows.append({"sharpe": float(r.mean() / r.std() * np.sqrt(252)),
                     "cagr": float(nav.iloc[-1] ** (1 / years) - 1),
                     "max_drawdown": float((nav / nav.cummax() - 1).min()),
                     "nav_net": float(nav.iloc[-1]), "seed": s})
    path = OUT / f"seed_audit_{track}.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


def build_tree(track: str) -> Path:
    seed_csv(track)
    res = OUT / f"results_{track}"
    res.mkdir(exist_ok=True)
    for d in sorted(RESULTS.iterdir()):
        if not d.is_dir():
            continue
        link = res / d.name
        if link.is_symlink() or link.exists():
            link.unlink()
        src = OUT / "runs" / d.name / track if d.name in HSP_TAGS + SEED_TAGS else d
        os.symlink(src, link, target_is_directory=True)
    # Inputs that scripts read: copied, not linked.
    shutil.copyfile(RESULTS / "phase_ii_matrix.csv", res / "phase_ii_matrix.csv")
    sc = OUT / f"seed_audit_{track}.csv"
    shutil.copyfile(sc if sc.exists() else RESULTS / "seed_audit.csv",
                    res / "seed_audit.csv")
    return res


def seed_figure(track: str, res: Path) -> Path:
    v0 = round(annualised_sharpe(
        pickle.load((res / "phase_i_v0_w252" / "closed_loop.pkl").open("rb"))["backtest"]
        .nav_net.pct_change().dropna()), 3)
    fig_dir = OUT / f"figures_{track}"
    fig_dir.mkdir(exist_ok=True)
    pf.RESULTS, pf.FIG = res, fig_dir
    src = inspect.getsource(pf.f4_seed)
    assert "    v0 = 0.371\n" in src
    ns = dict(vars(pf))
    exec(src.replace("    v0 = 0.371\n", f"    v0 = {v0!r}\n"), ns)   # in memory only
    ns["f4_seed"](pd.read_csv(res / "phase_ii_matrix.csv"))
    return fig_dir / "phase_ii_seed.png"


def main() -> None:
    for track in ("off", "published"):
        res = build_tree(track)
        gen = OUT / f"gen_{track}"
        gen.mkdir(exist_ok=True)
        cj.RESULTS = res
        rs.RESULTS, rs.GEN = res, gen
        with (OUT / f"collate_j4_{track}.log").open("w") as fh, contextlib.redirect_stdout(fh):
            cj.main()
        with (OUT / f"robust_stats_{track}.log").open("w") as fh, contextlib.redirect_stdout(fh):
            rs.main(["--phase-ii"])
        print(track, "seed figure ->", seed_figure(track, res), flush=True)


if __name__ == "__main__":
    main()
