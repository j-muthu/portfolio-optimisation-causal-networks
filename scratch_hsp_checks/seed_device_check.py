"""B2: FFNN determinism on one Phase I V0 rebalance (252-day window).

Rebuilds the joint matrix exactly as run_shakedown does (cached data only,
network blocked), selects K=17 drivers by cumulative correlation, then calls
fit_sensitivities_window with use_cache=False (so nothing is written to
cache/ffnn/) on CPU and MPS at several seeds. Also compares each fresh fit
with the cached S for that window and reports which device the cached
state_dict tensors live on.

Usage: python scratch_hsp_checks/seed_device_check.py [--date 2015-06-xx]
"""
from __future__ import annotations

import argparse
import io
import json
import socket
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
SCRATCH = ROOT / "scratch_hsp_checks"
sys.path.insert(0, str(ROOT))


def _blocked(*a, **k):
    raise RuntimeError("NETWORK BLOCKED by scratch_hsp_checks guard")


socket.socket.connect = _blocked          # type: ignore[assignment]
socket.socket.connect_ex = _blocked       # type: ignore[assignment]
socket.create_connection = _blocked       # type: ignore[assignment]

import torch                                                   # noqa: E402
import pipeline.sensitivities.ffnn as ffnn                     # noqa: E402
from pipeline.data import alignment                            # noqa: E402
from pipeline.data.assets import fetch_prices                  # noqa: E402
from pipeline.data.drivers import DRIVER_CATALOGUE, build_driver_pool  # noqa: E402
from pipeline.factor_selection.correlation_selector import select_top_k_corr  # noqa: E402
import scripts.run_phase_i as rpi                              # noqa: E402

WINDOW = 252
K = 17


def build_joint():
    universe = sorted(set(rpi.UNIVERSE_FILE.read_text().strip().split(",")))
    start_ts, end_ts = pd.Timestamp(rpi.DATA_START), pd.Timestamp(rpi.DATA_END)
    panel = fetch_prices(universe, start_ts, end_ts, use_cache=True)
    prices = panel.prices
    asset_returns = np.log(prices / prices.shift(1)).iloc[1:]
    cal = alignment.trading_calendar(start_ts, end_ts)
    specs = [s for s in DRIVER_CATALOGUE if s.name not in rpi.DROP_DRIVERS]
    pool = build_driver_pool(start_ts, end_ts, daily_index=cal, specs=specs, use_cache=True)
    joint = alignment.build_joint_matrix(
        drivers=pool.frame, assets=asset_returns, calendar=cal, drop_na="drivers_only",
    )
    return joint


def window_inputs(joint, t):
    cal = joint.frame.index
    end_pos = cal.searchsorted(t, side="right")
    jw = joint.frame.iloc[end_pos - WINDOW:end_pos]
    zs, _, _ = alignment.zscore_window(jw)
    dw, aw = zs[joint.driver_columns], zs[joint.asset_columns]
    sel = select_top_k_corr(dw, aw, K=K, rebalance_date=t)
    elig = joint.asset_eligibility.reindex(jw.index).reindex(columns=joint.asset_columns)
    return dw, aw, sel.selected, elig


def fit(dw, aw, selected, t, elig, device, seed):
    t0 = time.time()
    sw = ffnn.fit_sensitivities_window(
        drivers=dw, assets=aw, selected_drivers=selected, rebalance_date=t,
        asset_eligibility=elig, device=device, seed=seed, use_cache=False,
    )
    return sw, time.time() - t0


def cached_bundle(dw, aw, selected, t, elig):
    """Return (cache_key, bundle or None) using the pipeline's own key logic,
    with training disabled so a miss cannot train or write."""
    orig = ffnn._train_one_arch

    class Miss(Exception):
        pass

    def _raise(*a, **k):
        raise Miss()

    ffnn._train_one_arch = _raise
    try:
        sw = ffnn.fit_sensitivities_window(
            drivers=dw, assets=aw, selected_drivers=selected, rebalance_date=t,
            asset_eligibility=elig, use_cache=True,
        )
        key = sw.metadata["cache_key"]
    except Miss:
        return None, None
    finally:
        ffnn._train_one_arch = orig
    return key, torch.load(ffnn.CACHE_DIR / f"{key}.pt", weights_only=False, map_location="cpu")


def stored_tensor_locations(path: Path) -> dict:
    """Read the storage-location tags recorded inside a torch.save zip,
    without restoring tensors to a device."""
    import pickle

    locs: dict[str, int] = {}

    class U(pickle.Unpickler):
        def persistent_load(self, pid):
            # pid = ('storage', storage_type, key, location, numel)
            loc = pid[3]
            locs[loc] = locs.get(loc, 0) + 1
            return torch.empty(0)

        def find_class(self, mod, name):
            if mod.startswith("torch") and name.startswith("_rebuild"):
                return lambda *a, **k: torch.empty(0)
            return super().find_class(mod, name)

    with zipfile.ZipFile(path) as zf:
        name = [n for n in zf.namelist() if n.endswith("data.pkl")][0]
        U(io.BytesIO(zf.read(name))).load()
    return locs


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--date", default=None)
    args = p.parse_args()

    torch.set_num_threads(torch.get_num_threads())  # fixed for the whole run
    joint = build_joint()
    cal = joint.frame.index
    first = cal.searchsorted(pd.Timestamp(rpi.BACKTEST_START), side="left")
    last_safe = len(cal) - 21 - 1
    rdates = pd.DatetimeIndex(cal[first:last_safe:21])
    t = pd.Timestamp(args.date) if args.date else rdates[len(rdates) // 2]
    assert t in rdates, f"{t} is not a Phase I rebalance date"

    dw, aw, selected, elig = window_inputs(joint, t)
    key, bundle = cached_bundle(dw, aw, selected, t, elig)

    out = {"rebalance_date": str(t.date()), "selected": selected,
           "torch": torch.__version__, "best_device_here": ffnn.best_device(),
           "torch_threads": torch.get_num_threads(), "cache_key": key,
           "cache_hit": bundle is not None}
    if bundle is not None:
        out["cached_arch"] = bundle["arch"]
        out["cached_val_rmse"] = float(bundle["val_rmse"])
        out["cached_has_state_dict"] = "state_dict" in bundle
        out["cached_state_dict_storage_locations"] = stored_tensor_locations(
            ffnn.CACHE_DIR / f"{key}.pt")

    runs = {}
    plan = [("cpu", 0, "a"), ("cpu", 0, "b"), ("cpu", 1, "a")]
    if torch.backends.mps.is_available():
        plan += [("mps", 0, "a"), ("mps", 0, "b"), ("mps", 1, "a")]
    for dev, seed, rep in plan:
        sw, dt = fit(dw, aw, selected, t, elig, dev, seed)
        runs[(dev, seed, rep)] = sw
        print(f"fit device={dev} seed={seed} rep={rep}: arch={sw.arch} "
              f"val_rmse={sw.val_rmse:.6f} time={dt:.1f}s", flush=True)

    def mx(a, b):
        return float(np.abs(runs[a].S - runs[b].S).max())

    def rel(a, b):
        return float(np.abs(runs[a].S - runs[b].S).max() / np.abs(runs[b].S).max())

    cmp = {"cpu_seed0_vs_cpu_seed0": mx(("cpu", 0, "a"), ("cpu", 0, "b")),
           "cpu_seed0_vs_cpu_seed1": mx(("cpu", 0, "a"), ("cpu", 1, "a")),
           "cpu_seed0_vs_seed1_relative_to_max|S|": rel(("cpu", 0, "a"), ("cpu", 1, "a")),
           "max|S|_cpu_seed0": float(np.abs(runs[("cpu", 0, "a")].S).max()),
           "arch_cpu_seed0": runs[("cpu", 0, "a")].arch,
           "arch_cpu_seed1": runs[("cpu", 1, "a")].arch}
    if ("mps", 0, "a") in runs:
        cmp.update({
            "mps_seed0_vs_mps_seed0": mx(("mps", 0, "a"), ("mps", 0, "b")),
            "mps_seed0_vs_cpu_seed0": mx(("mps", 0, "a"), ("cpu", 0, "a")),
            "mps_seed0_vs_mps_seed1": mx(("mps", 0, "a"), ("mps", 1, "a")),
            "arch_mps_seed0_a": runs[("mps", 0, "a")].arch,
            "arch_mps_seed0_b": runs[("mps", 0, "b")].arch,
            "val_rmse_mps_seed0_a": runs[("mps", 0, "a")].val_rmse,
            "val_rmse_mps_seed0_b": runs[("mps", 0, "b")].val_rmse,
        })
    if bundle is not None:
        Sc = np.asarray(bundle["S"])
        for k_, sw in runs.items():
            cmp[f"cached_vs_{k_[0]}_seed{k_[1]}_{k_[2]}"] = float(np.abs(sw.S - Sc).max())
    out["comparisons"] = cmp
    (SCRATCH / "seed_device_check.json").write_text(json.dumps(out, indent=2, default=str))
    print(json.dumps(out, indent=2, default=str))


if __name__ == "__main__":
    main()
