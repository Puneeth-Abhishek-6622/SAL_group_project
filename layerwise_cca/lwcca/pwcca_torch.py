"""GPU (PyTorch) port of lwcca.pwcca: the same maths, float64 throughout, so scores match the NumPy
version to rounding. Used by scripts/03_run_cca.py --device cuda; see docs/09_large_models.md.
"""
from __future__ import annotations

from itertools import product

import numpy as np
import torch

from lwcca.pwcca import CCAResult

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False


def _inv_sqrt(cov: torch.Tensor, eps: float) -> torch.Tensor:
    d = cov.shape[0]
    reg = cov + eps * (torch.trace(cov) / d) * torch.eye(d, dtype=cov.dtype, device=cov.device)
    vals, vecs = torch.linalg.eigh(reg)
    vals = torch.clamp(vals, min=1e-12 * vals.max())
    return (vecs / torch.sqrt(vals)) @ vecs.T


def _standardised(z: torch.Tensor) -> torch.Tensor:
    z = z - z.mean(dim=0)
    sd = z.std(dim=0, correction=0)
    return z / torch.where(sd > 0, sd, torch.ones_like(sd))


def pwcca_score(x: torch.Tensor, y: torch.Tensor, a: torch.Tensor, b: torch.Tensor) -> float:
    x, y = x - x.mean(dim=0), y - y.mean(dim=0)
    u, v = x @ a, y @ b
    rho = (_standardised(u) * _standardised(v)).mean(dim=0)
    acts, variates = (x, u) if x.shape[1] <= y.shape[1] else (y, v)
    p, _ = torch.linalg.qr(variates)
    alpha = (p.T @ acts).abs().sum(dim=1)
    return float((alpha / alpha.sum()) @ rho)


def pwcca_train_dev_test(x: np.ndarray, y: np.ndarray, train: np.ndarray, dev: np.ndarray,
                         test: np.ndarray, eps_grid: list[float], device: str = 'cuda') -> CCAResult:
    """Same contract as lwcca.pwcca.pwcca_train_dev_test."""
    def t(z, idx):
        return torch.as_tensor(z[idx], dtype=torch.float64, device=device)

    xtr, ytr = t(x, train), t(y, train)
    xtr, ytr = xtr - xtr.mean(dim=0), ytr - ytr.mean(dim=0)
    n = xtr.shape[0] - 1
    cxx, cyy, cxy = xtr.T @ xtr / n, ytr.T @ ytr / n, xtr.T @ ytr / n
    del xtr, ytr
    xdv, ydv = t(x, dev), t(y, dev)
    k = min(cxx.shape[0], cyy.shape[0])
    wxs = {e: _inv_sqrt(cxx, e) for e in eps_grid}
    wys = {e: _inv_sqrt(cyy, e) for e in eps_grid}
    best = None
    for ex, ey in product(eps_grid, eps_grid):
        u, s, vt = torch.linalg.svd(wxs[ex] @ cxy @ wys[ey], full_matrices=False)
        a, b = wxs[ex] @ u[:, :k], wys[ey] @ vt.T[:, :k]
        dev_score = pwcca_score(xdv, ydv, a, b)
        if best is None or dev_score > best[0]:
            best = (dev_score, ex, ey, a, b, s)
    dev_score, ex, ey, a, b, s = best
    del xdv, ydv
    test_score = pwcca_score(t(x, test), t(y, test), a, b)
    return CCAResult(test_score, dev_score, ex, ey, s[:10].cpu().numpy())
