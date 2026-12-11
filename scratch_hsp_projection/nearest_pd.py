"""Higham (1988) nearest positive-definite matrix, as in the widely used
Python function (the one HSP's Algorithm 1 calls nearestPD)."""
from __future__ import annotations

import numpy as np


def is_pd(B: np.ndarray) -> bool:
    try:
        np.linalg.cholesky(B)
        return True
    except np.linalg.LinAlgError:
        return False


def nearest_pd(A: np.ndarray, return_iters: bool = False):
    B = (A + A.T) / 2
    _, s, V = np.linalg.svd(B)
    H = V.T @ np.diag(s) @ V
    A2 = (B + H) / 2
    A3 = (A2 + A2.T) / 2
    k = 1
    if not is_pd(A3):
        spacing = np.spacing(np.linalg.norm(A))
        I = np.eye(A.shape[0])
        while not is_pd(A3):
            mineig = np.min(np.real(np.linalg.eigvals(A3)))
            A3 += I * (-mineig * k ** 2 + spacing)
            k += 1
    return (A3, k - 1) if return_iters else A3
