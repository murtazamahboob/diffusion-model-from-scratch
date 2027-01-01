"""Synthetic data for the diffusion model — no downloads, no real data.

Two targets, both generated in code from a fixed seed:

* 2-D targets (``make_moons`` / ``make_rings``): small multi-modal
  distributions a denoiser must recover. Moons are the classic
  two-interleaving-half-circles; rings are two concentric circles.
  Both live roughly in [-1.5, 1.5]^2.
* 8x8 digit-like patterns (``make_digit_patterns``): ten hand-drawn
  templates (digits 0-9 on an 8x8 grid) with pixel jitter, so the
  image denoiser has something structured — but still toy — to learn.
"""

from __future__ import annotations

import numpy as np

_DIGITS = [
    # 0
    ["  ####  ",
     " ##  ## ",
     " ##  ## ",
     " ##  ## ",
     " ##  ## ",
     " ##  ## ",
     " ##  ## ",
     "  ####  "],
    # 1
    ["   ##   ",
     "  ###   ",
     "   ##   ",
     "   ##   ",
     "   ##   ",
     "   ##   ",
     "   ##   ",
     "  ##### "],
    # 2
    ["  ####  ",
     " ##  ## ",
     "     ## ",
     "    ##  ",
     "   ##   ",
     "  ##    ",
     " ##     ",
     " ###### "],
    # 3
    ["  ####  ",
     " ##  ## ",
     "     ## ",
     "   ###  ",
     "     ## ",
     "     ## ",
     " ##  ## ",
     "  ####  "],
    # 4
    ["    ##  ",
     "   ###  ",
     "  ####  ",
     " ## ##  ",
     " ###### ",
     "    ##  ",
     "    ##  ",
     "    ##  "],
    # 5
    [" ###### ",
     " ##     ",
     " #####  ",
     "     ## ",
     "     ## ",
     "     ## ",
     " ##  ## ",
     "  ####  "],
    # 6
    ["  ####  ",
     " ##     ",
     " ##     ",
     " #####  ",
     " ##  ## ",
     " ##  ## ",
     " ##  ## ",
     "  ####  "],
    # 7
    [" ###### ",
     "     ## ",
     "    ##  ",
     "    ##  ",
     "   ##   ",
     "   ##   ",
     "  ##    ",
     "  ##    "],
    # 8
    ["  ####  ",
     " ##  ## ",
     " ##  ## ",
     "  ####  ",
     " ##  ## ",
     " ##  ## ",
     " ##  ## ",
     "  ####  "],
    # 9
    ["  ####  ",
     " ##  ## ",
     " ##  ## ",
     " ##  ## ",
     "  ##### ",
     "     ## ",
     "     ## ",
     "  ####  "],
]


def make_moons(n: int = 2000, noise: float = 0.08,
               seed: int = 42) -> np.ndarray:
    """Two interleaving half-circles (sklearn's make_moons, re-derived).

    Returns an (n, 2) array roughly in [-1.5, 1.5]^2.
    """
    rng = np.random.default_rng(seed)
    n1 = n // 2
    n2 = n - n1
    a1 = rng.uniform(0.0, np.pi, n1)
    a2 = rng.uniform(0.0, np.pi, n2)
    x1 = np.stack([np.cos(a1), np.sin(a1)], axis=1)
    x2 = np.stack([1.0 - np.cos(a2), 1.0 - np.sin(a2) - 0.5], axis=1)
    x = np.concatenate([x1, x2], axis=0)
    x = x + rng.normal(0.0, noise, size=x.shape)
    return x


def make_rings(n: int = 2000, noise: float = 0.05,
               seed: int = 42) -> np.ndarray:
    """Two concentric rings (radii 0.5 and 1.2)."""
    rng = np.random.default_rng(seed)
    n1 = n // 2
    n2 = n - n1
    a1 = rng.uniform(0.0, 2 * np.pi, n1)
    a2 = rng.uniform(0.0, 2 * np.pi, n2)
    r1 = 0.5 + rng.normal(0.0, noise, n1)
    r2 = 1.2 + rng.normal(0.0, noise, n2)
    x1 = np.stack([r1 * np.cos(a1), r1 * np.sin(a1)], axis=1)
    x2 = np.stack([r2 * np.cos(a2), r2 * np.sin(a2)], axis=1)
    return np.concatenate([x1, x2], axis=0)


def _template_array() -> np.ndarray:
    arr = np.zeros((10, 8, 8), dtype=np.float64)
    for d, rows in enumerate(_DIGITS):
        for i, row in enumerate(rows):
            for j, ch in enumerate(row):
                arr[d, i, j] = 1.0 if ch == "#" else 0.0
    return arr


def digit_templates() -> np.ndarray:
    """The ten clean 8x8 digit templates, shape (10, 8, 8), values 0/1."""
    return _template_array()


def make_digit_patterns(n_per_digit: int = 100, flip_p: float = 0.05,
                        noise: float = 0.05, seed: int = 42) -> np.ndarray:
    """Jittered copies of the ten digit templates, flattened to (N, 64).

    Each sample picks a digit uniformly, flips each pixel with
    probability ``flip_p`` and adds Gaussian noise, then clips to
    [0, 1]. The result is a toy image distribution: structured
    enough to learn, small enough to train in seconds.
    """
    rng = np.random.default_rng(seed)
    templates = _template_array()
    n = 10 * n_per_digit
    digits = rng.integers(0, 10, size=n)
    x = templates[digits].copy()
    flips = rng.random(x.shape) < flip_p
    x[flips] = 1.0 - x[flips]
    x = x + rng.normal(0.0, noise, size=x.shape)
    x = np.clip(x, 0.0, 1.0)
    return x.reshape(n, 64)


def train_test_split(x: np.ndarray, test_frac: float = 0.2,
                     seed: int = 7) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic shuffle split."""
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(x))
    n_test = int(round(len(x) * test_frac))
    return x[idx[n_test:]], x[idx[:n_test]]
