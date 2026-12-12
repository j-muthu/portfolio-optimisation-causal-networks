"""Regenerate every backtest bundle in results/ with the fixed pipeline
(HSP's published clustering, simple-return compounding), in parallel.

The cell list and each cell's settings come from the arXiv v1 bundles backed
up in ~/thesis-arxiv-v1-results/ (212 bundles). Every cell runs through the
repository's own launcher via run_cell.py (offline guards), with K = 17 and
the discovery cache, as the stored configurations record. Before a cell runs,
its closed_loop.pkl, shakedown_bundle.pkl and utility.parquet are removed, so
the feedback loop starts empty as in the original runs (the closed loop
resumes from an existing utility.parquet). Logs go to
results/reproduction_logs/<tag>.log.

Usage: python scratch_hsp_projection/regenerate.py [--workers 8] [--only REGEX]
"""
from __future__ import annotations

import argparse
import re
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BACKUP = Path.home() / "thesis-arxiv-v1-results"
RESULTS = ROOT / "results"
LOGS = RESULTS / "reproduction_logs"
PY = str(ROOT / ".venv" / "bin" / "python")
RUNNER = str(Path(__file__).resolve().parent / "run_cell.py")


def command(tag: str) -> list[str]:
    m = re.fullmatch(r"phase_i_(v0|v0prime|v1|v2)(_varlingam)?_w(\d+)(?:_k(\d+))?(?:_a([\d.]+)_g([\d.]+))?", tag)
    if m:
        variant, varl, w, k, a, g = m.groups()
        cmd = ["scripts.run_phase_i", "--variant", {"v0": "V0", "v0prime": "V0prime", "v1": "V1", "v2": "V2"}[variant],
               "--window", w, "--k", k or "17", "--discovery-cache"]
        if varl:
            cmd += ["--discovery-method", "varlingam"]
        if k:
            cmd += ["--tag-suffix", f"_k{k}"]
        if a:
            cmd += ["--alpha", a, "--gamma", g, "--tag-suffix", f"_a{a}_g{g}"]
        return cmd
    m = re.fullmatch(r"phase_ii_seed_audit_v1_w252_s(\d+)", tag)
    if m:
        return ["scripts.run_seed_audit", "--start-seed", m.group(1), "--n-seeds", "1"]
    m = re.fullmatch(r"oos_(?:corr_hrp|dynotears_(\w+?))_w(\d+)", tag)
    if m:
        return ["scripts.run_oos_slice", "--allocator", m.group(1) or "CORR", "--window", m.group(2)]
    fixed = {"corr_hrp": "CORR", "ew": "EW", "ivp": "IVP", "herc_corr": "HERCC"}
    m = re.fullmatch(r"phase_ii_(corr_hrp|ew|ivp|herc_corr)_w(\d+)", tag)
    if m:
        return ["scripts.run_phase_ii", "--method", "dynotears", "--allocator", fixed[m.group(1)],
                "--window", m.group(2)]
    m = re.fullmatch(r"phase_ii_(dynotears|varlingam|granger)_(\w+?)_w(\d+)(?:_tau([\d.]+))?(?:_cost(\d+))?", tag)
    if m:
        method, alloc, w, tau, cost = m.groups()
        cmd = ["scripts.run_phase_ii", "--method", method, "--allocator", alloc, "--window", w]
        if tau:
            cmd += ["--tau", tau]
        if cost:
            cmd += ["--transaction-cost-bps", cost, "--tag-suffix", f"_cost{cost}"]
        return cmd
    raise ValueError(f"no launcher rule for {tag}")


def expected_minutes(tag: str) -> float:
    if re.fullmatch(r"phase_i_v0_w\d+(_k\d+)?", tag):
        return 9
    if "varlingam" in tag and tag.startswith("phase_i"):
        return 4
    if "seed_audit" in tag:
        return 2.5
    return 1


def run(tag: str) -> tuple[str, int, float]:
    for name in ("closed_loop.pkl", "shakedown_bundle.pkl", "utility.parquet"):
        (RESULTS / tag / name).unlink(missing_ok=True)
    t0 = time.time()
    with (LOGS / f"{tag}.log").open("w") as fh:
        rc = subprocess.run([PY, RUNNER, *command(tag)], cwd=ROOT, stdout=fh,
                            stderr=subprocess.STDOUT).returncode
    return tag, rc, (time.time() - t0) / 60


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--only", default=None)
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()
    tags = sorted(d.parent.name for d in BACKUP.glob("*/closed_loop.pkl"))
    if args.only:
        tags = [t for t in tags if re.search(args.only, t)]
    for t in tags:
        command(t)  # fail fast on an unknown tag
    if args.dry_run:
        for t in tags:
            print(t, " ".join(command(t)))
        return
    LOGS.mkdir(parents=True, exist_ok=True)
    tags.sort(key=expected_minutes, reverse=True)
    failed = []
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(run, t) for t in tags]
        for i, f in enumerate(as_completed(futs), 1):
            tag, rc, mins = f.result()
            print(f"[{time.strftime('%H:%M:%S')}] {i}/{len(tags)} {tag} rc={rc} {mins:.1f} min", flush=True)
            if rc != 0:
                failed.append(tag)
    print("failed:", failed or "none", flush=True)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
