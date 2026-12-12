"""Tests for HSP's published clustering step and for compounding the backtest
on simple returns."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import linkage

from pipeline.closed_loop import prices_from_log_returns
from pipeline.portfolio._old_v123 import nearest_psd
from pipeline.portfolio.hrp import hrp_weights, quasi_diagonal_order, recursive_bisection
from pipeline.portfolio.hsp import hsp_weights_from_S, nearest_pd, sample_covariance
from pipeline.sensitivities.sensitivity_matrix import distance_from_S


def _fixture(n_assets: int = 12, k: int = 5, t: int = 120, seed: int = 0):
    rng = np.random.default_rng(seed)
    names = [f"A{i}" for i in range(n_assets)]
    S = rng.normal(size=(n_assets, k))
    returns = pd.DataFrame(rng.normal(0, 0.01, size=(t, n_assets)), columns=names,
                           index=pd.bdate_range("2020-01-01", periods=t))
    return S, names, returns


def test_nearest_pd_is_positive_definite_and_matches_the_psd_projection():
    S, names, _ = _fixture()
    D = distance_from_S(S, names).to_numpy()
    B = nearest_pd(D)
    np.linalg.cholesky(B)  # raises if B is not positive definite
    # The positive part is the PSD projection; Higham adds only a tiny loading.
    assert np.abs(B - nearest_psd(D)).max() < 1e-10


def test_published_clustering_is_single_linkage_on_the_rows_of_nearest_pd():
    S, names, returns = _fixture()
    D = distance_from_S(S, names)
    B = nearest_pd(D.to_numpy())
    order = quasi_diagonal_order(linkage(B, "single"), n_items=len(names))
    cov = sample_covariance(returns).loc[D.index, D.columns].to_numpy()
    expected = recursive_bisection(cov, order)
    expected = pd.Series(expected / expected.sum(), index=names)
    got = hsp_weights_from_S(S, names, returns)
    np.testing.assert_allclose(got.to_numpy(), expected.to_numpy(), atol=1e-14)


def test_condensed_clustering_reproduces_the_arxiv_v1_path():
    S, names, returns = _fixture()
    D = distance_from_S(S, names)
    cov = sample_covariance(returns).loc[D.index, D.columns]
    expected = hrp_weights(D, cov)
    got = hsp_weights_from_S(S, names, returns, clustering="condensed")
    pd.testing.assert_series_equal(got, expected)


def test_prices_compound_simple_returns_from_log_returns():
    log_r = pd.DataFrame({"x": [0.10, -0.05, np.nan, 0.02], "y": [0.0, 0.3, -0.2, 0.1]})
    prices = prices_from_log_returns(log_r)
    np.testing.assert_allclose(prices.to_numpy(), np.exp(log_r.fillna(0.0).cumsum()).to_numpy())
    np.testing.assert_allclose(prices.pct_change().iloc[1:].to_numpy(),
                               np.expm1(log_r.fillna(0.0)).iloc[1:].to_numpy())
