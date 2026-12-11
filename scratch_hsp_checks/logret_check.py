"""Side check: the backtest compounds daily LOG returns as if they were simple
returns (shakedown.py:224 makes log returns; closed_loop.py:265 builds
prices = cumprod(1 + log return)). Recompute V0 net Sharpe from the STORED
weights with (a) log returns, as the pipeline does, and (b) simple returns.
Cached prices only; network blocked.
"""
import pickle
import socket
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def _blocked(*a, **k):
    raise RuntimeError("NETWORK BLOCKED")


socket.socket.connect = _blocked
socket.create_connection = _blocked

from pipeline.data.assets import fetch_prices                 # noqa: E402
from pipeline.evaluation.metrics import annualised_sharpe     # noqa: E402
import scripts.run_phase_i as rpi                             # noqa: E402

universe = sorted(set(rpi.UNIVERSE_FILE.read_text().strip().split(",")))
prices = fetch_prices(universe, pd.Timestamp(rpi.DATA_START), pd.Timestamp(rpi.DATA_END),
                      use_cache=True).prices
logret = np.log(prices / prices.shift(1)).iloc[1:]
simple = np.expm1(logret)

for w in (252, 504):
    bt = pickle.load(open(ROOT / f"results/phase_i_v0_w{w}/closed_loop.pkl", "rb"))["backtest"]
    out = {}
    for name, R in (("log_as_simple (pipeline)", logret), ("true_simple", simple)):
        nav = [1.0]
        prev = None
        for rec in bt.rebalances:
            idx = rec.holding_returns.index
            wts = rec.weights
            r = R.reindex(index=idx, columns=rec.asset_names).fillna(0.0) @ wts
            to = rec.turnover
            r.iloc[0] -= to * 5.0 / 10_000
            for x in r:
                nav.append(nav[-1] * (1 + x))
        nav = pd.Series(nav)
        out[name] = annualised_sharpe(nav.pct_change().dropna())
    print(w, {k: round(v, 4) for k, v in out.items()},
          "stored:", round(annualised_sharpe(bt.nav_net.pct_change().dropna()), 4))
