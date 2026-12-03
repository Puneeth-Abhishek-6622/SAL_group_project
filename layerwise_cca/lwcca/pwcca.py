"""Regularised CCA and projection-weighted CCA (PWCCA), written from scratch in NumPy.

Fit on train (X: n x d1 model representation, Y: n x d2 property view):
    Cxx_e = Cxx + eps_x * (tr(Cxx)/d1) * I         (same for Y)
    M     = Cxx_e^{-1/2} Cxy Cyy_e^{-1/2} = U S V^T
    A     = Cxx_e^{-1/2} U[:, :k],  B = Cyy_e^{-1/2} V[:, :k],  k = min(d1, d2)
Score on held-out data (projections are NOT refit):
    u_i = X a_i, v_i = Y b_i,  rho_i = corr(u_i, v_i)               (signed)
    Projection weights (Morcos et al., 2018) on the lower-dimensional view W (X on a tie):
    P = orthonormal basis (QR) of that view's canonical variates,
    alpha_i = sum_j |<p_i, w_j>| over the centred units w_j of W,  alpha <- alpha / sum(alpha)
    PWCCA = sum_i alpha_i rho_i
Choosing the smaller view follows the authors' reference code: one-hot labels for phone/word,
log-mel for CCA-mel, and the model layer for CCA-intra (equal dimensions).
The regulariser is scaled by the mean eigenvalue, so one epsilon grid fits all layers.
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import product

import numpy as np


def _inv_sqrt(cov: np.ndarray, eps: float) -> np.ndarray:
    d = cov.shape[0]
    reg = cov + eps * (np.trace(cov) / d) * np.eye(d)
    vals, vecs = np.linalg.eigh(reg)
    vals = np.maximum(vals, 1e-12 * vals.max())
    return (vecs / np.sqrt(vals)) @ vecs.T


def _standardised(z: np.ndarray) -> np.ndarray:
    z = z - z.mean(axis=0)
    sd = z.std(axis=0)
    return z / np.where(sd > 0, sd, 1.0)


def pwcca_score(x: np.ndarray, y: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
    """Score held-out views x, y with learned directions a, b."""
    x = np.asarray(x, np.float64)
    y = np.asarray(y, np.float64)
    x, y = x - x.mean(axis=0), y - y.mean(axis=0)
    u, v = x @ a, y @ b
    rho = (_standardised(u) * _standardised(v)).mean(axis=0)
    acts, variates = (x, u) if x.shape[1] <= y.shape[1] else (y, v)
    p, _ = np.linalg.qr(variates)
    alpha = np.abs(p.T @ acts).sum(axis=1)
    return float((alpha / alpha.sum()) @ rho)


@dataclass
class CCAResult:
    test_score: float
    dev_score: float
    eps_x: float
    eps_y: float
    train_corrs: np.ndarray  # top canonical correlations on train (for diagnostics)


class RegularisedCCA:
    """Pre-computes train covariances once; fits for any (eps_x, eps_y)."""

    def __init__(self, x: np.ndarray, y: np.ndarray):
        x = np.asarray(x, np.float64)
        y = np.asarray(y, np.float64)
        self.mx, self.my = x.mean(axis=0), y.mean(axis=0)
        x, y = x - self.mx, y - self.my
        n = x.shape[0] - 1
        self.cxx, self.cyy, self.cxy = x.T @ x / n, y.T @ y / n, x.T @ y / n
        self._wx: dict[float, np.ndarray] = {}
        self._wy: dict[float, np.ndarray] = {}

    def fit(self, eps_x: float, eps_y: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        wx = self._wx.setdefault(eps_x, _inv_sqrt(self.cxx, eps_x))
        wy = self._wy.setdefault(eps_y, _inv_sqrt(self.cyy, eps_y))
        u, s, vt = np.linalg.svd(wx @ self.cxy @ wy, full_matrices=False)
        k = min(self.cxx.shape[0], self.cyy.shape[0])
        return wx @ u[:, :k], wy @ vt.T[:, :k], s[:k]


def pwcca_train_dev_test(x: np.ndarray, y: np.ndarray, train: np.ndarray, dev: np.ndarray,
                         test: np.ndarray, eps_grid: list[float]) -> CCAResult:
    """Learn on train, choose (eps_x, eps_y) by dev PWCCA, report test PWCCA."""
    cca = RegularisedCCA(x[train], y[train])
    best = None
    for ex, ey in product(eps_grid, eps_grid):
        a, b, s = cca.fit(ex, ey)
        dev_score = pwcca_score(x[dev], y[dev], a, b)
        if best is None or dev_score > best[0]:
            best = (dev_score, ex, ey, a, b, s)
    dev_score, ex, ey, a, b, s = best
    return CCAResult(pwcca_score(x[test], y[test], a, b), dev_score, ex, ey, s[:10])
