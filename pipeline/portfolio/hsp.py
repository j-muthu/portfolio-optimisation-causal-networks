"""Hierarchical Sensitivity Parity (Rodriguez-Dominguez 2023). This is HRP
with the correlation distance replaced by Euclidean distance in sensitivity
space.

V0, V1 and V2 differ only in how the input ``S`` was selected upstream.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist, squareform

from pipeline.portfolio._old_v123 import nearest_psd
from pipeline.portfolio.hrp import hrp_weights
from pipeline.sensitivities.sensitivity_matrix import distance_from_S

logger = logging.getLogger(__name__)


# Covariance helpers
def sample_covariance(returns: pd.DataFrame) -> pd.DataFrame:
    """Return the sample covariance of asset returns over the supplied window."""
    return returns.cov()


def ledoit_wolf_covariance(returns: pd.DataFrame) -> pd.DataFrame:
    """Return the Ledoit-Wolf shrunk covariance (useful when N is close to T)."""
    from sklearn.covariance import LedoitWolf

    lw = LedoitWolf().fit(returns.dropna().to_numpy())
    return pd.DataFrame(lw.covariance_, index=returns.columns, columns=returns.columns)


def defactored_covariance(returns: pd.DataFrame) -> pd.DataFrame:
    """Return the single-factor residual covariance. I regress each asset on
    the equal-weight cross-sectional mean and take the covariance of the
    residuals (same ddof as ``DataFrame.cov``). This is the de-factoring
    control that uses no edge directions.
    """
    rets = returns.dropna()
    X = rets.to_numpy(dtype=float)
    X = X - X.mean(axis=0)
    m = X.mean(axis=1)
    beta = (X.T @ m) / max(float(m @ m), 1e-300)
    resid = X - np.outer(m, beta)
    cov = (resid.T @ resid) / (len(rets) - 1)
    return pd.DataFrame(cov, index=rets.columns, columns=rets.columns)


# Nearest positive-definite matrix
def _is_positive_definite(matrix: np.ndarray) -> bool:
    try:
        np.linalg.cholesky(matrix)
        return True
    except np.linalg.LinAlgError:
        return False


def nearest_pd(matrix: np.ndarray) -> np.ndarray:
    """Return the nearest positive-definite matrix (Higham 1988).

    This is the widely used Python function that HSP's Algorithm 1 calls
    ``nearestPD``. It takes the positive part of the symmetrised matrix and,
    while the Cholesky factorisation fails, adds a growing multiple of the
    identity.
    """
    sym = (matrix + matrix.T) / 2
    _, s, V = np.linalg.svd(sym)
    H = V.T @ np.diag(s) @ V
    A2 = (sym + H) / 2
    A3 = (A2 + A2.T) / 2
    if _is_positive_definite(A3):
        return A3
    spacing = np.spacing(np.linalg.norm(matrix))
    identity = np.eye(matrix.shape[0])
    k = 1
    while not _is_positive_definite(A3):
        min_eig = np.min(np.real(np.linalg.eigvals(A3)))
        A3 += identity * (-min_eig * k ** 2 + spacing)
        k += 1
    return A3


# HSP weights
def hsp_weights_from_S(
    S: np.ndarray,
    asset_names: list[str],
    returns_window: pd.DataFrame,
    linkage_method: str = "single",
    use_ledoit_wolf: bool = False,
    clustering: str = "published",
    psd_project_distance: bool = False,
) -> pd.Series:
    """Return HSP weights from an ``(N, K)`` sensitivity matrix and a return
    window.

    The rows of ``S`` must align with ``asset_names``, and ``D`` is the
    Euclidean distance between them. ``clustering`` sets how ``D`` enters the
    linkage:

    - ``"published"`` (the default) is HSP's step (Algorithm 1, eq. 48):
      ``B = nearest_pd(D)``, then single linkage on the rows of ``B`` as
      observations under the Euclidean metric.
    - ``"condensed"`` is the arXiv v1 behaviour: linkage on ``D`` itself as a
      condensed distance. ``psd_project_distance`` applies only here and
      projects ``D`` to the nearest PSD matrix first. Leave it off, because a
      Euclidean distance matrix has 1 positive eigenvalue and the projection
      collapses it to rank 1 (see ``directed._hrp_from_distance``).

    Quasi-diagonalisation and recursive bisection are the same either way.
    """
    if S.shape[0] != len(asset_names):
        raise ValueError(
            f"S has {S.shape[0]} rows but {len(asset_names)} asset_names"
        )
    returns = returns_window[asset_names].dropna()
    D = distance_from_S(S, asset_names)
    if clustering == "published":
        if psd_project_distance:
            raise ValueError("psd_project_distance applies only to clustering='condensed'")
        B = nearest_pd(D.to_numpy())
        linkage_distance = pd.DataFrame(
            squareform(pdist(B, metric="euclidean")), index=D.index, columns=D.columns
        )
    elif clustering == "condensed":
        linkage_distance = D
        if psd_project_distance:
            linkage_distance = pd.DataFrame(
                nearest_psd(D.to_numpy()), index=D.index, columns=D.columns
            )
    else:
        raise ValueError(f"clustering must be 'published' or 'condensed', got {clustering!r}")
    cov_fn = ledoit_wolf_covariance if use_ledoit_wolf else sample_covariance
    cov = cov_fn(returns)
    # Align cov to the index ordering of D as a precaution.
    cov = cov.loc[D.index, D.columns]
    return hrp_weights(linkage_distance, cov, linkage_method=linkage_method)


def hsp_weights_from_window(
    window,  # SensitivityWindow
    returns_window: pd.DataFrame,
    **kwargs,
) -> pd.Series:
    """Convenience wrapper that takes ``S`` and ``asset_names`` from a
    SensitivityWindow."""
    return hsp_weights_from_S(
        S=window.S,
        asset_names=window.asset_names,
        returns_window=returns_window,
        **kwargs,
    )


__all__ = [
    "sample_covariance",
    "ledoit_wolf_covariance",
    "defactored_covariance",
    "nearest_pd",
    "hsp_weights_from_S",
    "hsp_weights_from_window",
]
