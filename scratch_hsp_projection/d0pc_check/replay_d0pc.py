"""Is the arXiv v1 D0pc bundle the projected-distance version? Replay
DYNOTEARS D0pc at 252 days with directed._hrp_from_distance forced to
psd_project_distance=True and False, into this folder, and compare weights
with the v1 bundle and the regenerated one."""
import pickle, sys
from pathlib import Path
import pandas as pd
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import run_cell  # noqa: F401  (offline guards)
import pipeline.portfolio.directed as dr
from pipeline.data.drivers import DRIVER_CATALOGUE
from pipeline.shakedown import run_shakedown
import scripts.run_phase_ii as r2

orig = dr._hrp_from_distance
def weights(bt):
    return {pd.Timestamp(x.rebalance_date): x.weights for x in bt.rebalances}
def maxdw(a, b):
    return max(float((a[t] - b[t].reindex(a[t].index)).abs().max()) for t in a), \
        sum(float((a[t] - b[t].reindex(a[t].index)).abs().max()) > 1e-12 for t in a)
v1 = weights(pickle.load(open(Path.home() / "thesis-arxiv-v1-results/phase_ii_dynotears_D0pc_w252/closed_loop.pkl", "rb"))["backtest"])
new = weights(pickle.load(open(HERE.parents[1] / "results/phase_ii_dynotears_D0pc_w252/closed_loop.pkl", "rb"))["backtest"])
print("regenerated vs v1: max |dw|, n rebalances differing =", maxdw(new, v1))
for psd in ((False,) if len(sys.argv) > 1 else (True, False)):
    dr._hrp_from_distance = lambda *a, psd=psd, **k: orig(*a, **{**k, "psd_project_distance": psd})
    res = run_shakedown(start=r2.DATA_START, end=r2.DATA_END, backtest_start=r2.BACKTEST_START,
                        universe_override=r2.UNIVERSE_FILE.read_text().strip().split(","),
                        driver_specs=[s for s in DRIVER_CATALOGUE if s.name not in r2.DROP_DRIVERS],
                        K_default=10, use_k_calibration=False, window_size=252, lookback_days=252,
                        holding_days=21, rebalance_step_days=21, transaction_cost_bps=5.0,
                        selection_method="asset_only", discovery_method="dynotears", allocator="D0pc",
                        graph_tau=0.0, discovery_kwargs=None, tag="d0pc_check",
                        output_dir=HERE / f"psd_{psd}{sys.argv[1] if len(sys.argv) > 1 else ''}", use_cache=True, discovery_cache=True)
    w = weights(res.closed_loop.backtest)
    print(f"psd_project_distance={psd}: vs v1 {maxdw(w, v1)}, vs regenerated {maxdw(w, new)}")
