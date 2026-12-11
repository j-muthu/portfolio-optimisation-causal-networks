"""Run the paper's three collation scripts unchanged on one return track,
with every read and write redirected into scratch_hsp_checks/logret/.

  track "log":    results_log/<tag> are symlinks to the original bundles, so
                  this reproduces the committed outputs (a harness check);
  track "simple": results_simple/<tag> hold the simple-return backtests.

Scripts run: scripts.collate_phase_ii (matrix + bootstrap contrasts),
scripts.robust_stats --phase-ii (PSR/DSR, SPA, MCS, report macros) and
scripts.collate_oos (out-of-sample levels, contrasts, macros).

Usage: python scratch_hsp_checks/logret/run_collations.py --track simple
"""
from __future__ import annotations

import argparse
import contextlib
import socket
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))


def _blocked(*a, **k):
    raise RuntimeError("NETWORK BLOCKED by scratch_hsp_checks guard")


socket.socket.connect = _blocked          # type: ignore[assignment]
socket.socket.connect_ex = _blocked       # type: ignore[assignment]
socket.create_connection = _blocked       # type: ignore[assignment]

import scripts.collate_phase_ii as cp     # noqa: E402
import scripts.collate_oos as co          # noqa: E402
import scripts.robust_stats as rs         # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--track", choices=("log", "simple"), required=True)
    p.add_argument("--only", default="phase_ii,robust,oos")
    args = p.parse_args()
    res = OUT / f"results_{args.track}"
    gen = OUT / f"gen_{args.track}"
    gen.mkdir(exist_ok=True)
    assert res.is_dir() and str(res).startswith(str(OUT))

    cp.RESULTS = res
    co.RESULTS = res
    co.GEN_DIRS = (gen,)
    rs.RESULTS = res
    rs.GEN = gen

    jobs = {"phase_ii": lambda: cp.main(),
            "robust": lambda: rs.main(["--phase-ii"]),
            "oos": lambda: co.main()}
    for name in args.only.split(","):
        t0 = time.time()
        with (OUT / f"{name}_{args.track}.log").open("w") as fh, \
                contextlib.redirect_stdout(fh):
            jobs[name]()
        print(f"{name} ({args.track}) done in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
