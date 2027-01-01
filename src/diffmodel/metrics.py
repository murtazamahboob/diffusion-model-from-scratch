"""Honest evaluation metrics for generated samples.

* ``mmd_rbf`` — maximum mean discrepancy with a Gaussian (RBF)
  kernel, bandwidth set by the median pairwise distance (the
  standard median heuristic, computed deterministically). MMD = 0
  means the two samples are indistinguishable to the kernel; smaller
  is closer to the real distribution.
* ``histogram_distance_2d`` — binned 2-D histogram distance, a
  second, interpretable check for the 2-D targets.
* ``gaussian_baseline`` — the honest baseline every generated set is
  compared against: a single Gaussian fit to the training data
  (mean + covariance). A diffusion model that cannot beat "one blob"
  has learned nothing about the shape; the benchmark gates on it.
"""

from __future__ import annotations

import numpy as np


def _rbf_kernel(x: np.ndarray, y: np.ndarray, bandwidth: float) -> np.ndarray:
    sq = (np.sum(x ** 2, axis=1)[:, None] + np.sum(y ** 2, axis=1)[None, :]
          - 2.0 * x @ y.T)
    sq = np.maximum(sq, 0.0)
    return np.exp(-sq / (2.0 * bandwidth ** 2))


def _median_bandwidth(x: np.ndarray, y: np.ndarray) -> float:
    z = np.concatenate([x, y], axis=0)
    # Deterministic subsample for the pairwise distances (at most 400).
    if len(z) > 400:
        z = z[:400]
    d = np.sqrt(np.maximum(
        np.sum(z ** 2, axis=1)[:, None] + np.sum(z ** 2, axis=1)[None, :]
        - 2.0 * z @ z.T, 0.0))
    iu = d[np.triu_indices(len(z), k=1)]
    med = float(np.median(iu))
    return med if med > 1e-6 else 1.0


def mmd_rbf(x: np.ndarray, y: np.ndarray) -> float:
    """RBF-kernel MMD^2 between two samples (unbiased estimator)."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if len(x) < 2 or len(y) < 2:
        raise ValueError("mmd_rbf needs at least 2 points per sample")
    bw = _median_bandwidth(x, y)
    kxx = _rbf_kernel(x, x, bw)
    kyy = _rbf_kernel(y, y, bw)
    kxy = _rbf_kernel(x, y, bw)
    n, m = len(x), len(y)
    mmd2 = (kxx.sum() - np.trace(kxx)) / (n * (n - 1)) \
        + (kyy.sum() - np.trace(kyy)) / (m * (m - 1)) \
        - 2.0 * kxy.mean()
    return float(max(mmd2, 0.0))


def histogram_distance_2d(x: np.ndarray, y: np.ndarray, bins: int = 12,
                          limits: tuple[float, float] = (-2.0, 2.0)) -> float:
    """L1 distance between normalised 2-D histograms (0 = identical)."""
    hx, _, _ = np.histogram2d(x[:, 0], x[:, 1], bins=bins,
                              range=[limits, limits])
    hy, _, _ = np.histogram2d(y[:, 0], y[:, 1], bins=bins,
                              range=[limits, limits])
    px = hx / max(hx.sum(), 1)
    py = hy / max(hy.sum(), 1)
    return float(np.abs(px - py).sum())


def gaussian_baseline(train: np.ndarray, n: int, seed: int = 5) -> np.ndarray:
    """Samples from a single Gaussian fit to ``train`` (mean + cov)."""
    rng = np.random.default_rng(seed)
    mean = train.mean(axis=0)
    cov = np.cov(train.T)
    cov = np.atleast_2d(cov) + 1e-6 * np.eye(train.shape[1])
    return rng.multivariate_normal(mean, cov, size=n)
