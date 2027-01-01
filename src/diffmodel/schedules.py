"""Noise schedules for Denoising Diffusion Probabilistic Models (DDPM).

A schedule is a sequence of per-step noise levels ``beta_t`` in (0, 1).
From it, the forward process is fully determined:

    q(x_t | x_0) = N(sqrt(alphas_cumprod_t) * x_0,
                     (1 - alphas_cumprod_t) * I)

so any timestep can be sampled in closed form in one step — no
iterative noising is ever needed. Two schedules are provided:

* ``linear`` — the original DDPM schedule, beta from 1e-4 to 0.02.
* ``cosine`` — the Nichol & Dhariwal schedule, which adds noise more
  slowly near t = 0 and t = T and keeps more signal in the middle.
"""

from __future__ import annotations

import math

import numpy as np


class Schedule:
    """A DDPM noise schedule over ``timesteps`` steps."""

    def __init__(self, betas: np.ndarray, kind: str):
        betas = np.asarray(betas, dtype=np.float64)
        if betas.ndim != 1 or len(betas) < 2:
            raise ValueError("betas must be a 1-D array of length >= 2")
        if np.any(betas <= 0.0) or np.any(betas >= 1.0):
            raise ValueError("all betas must lie in (0, 1)")
        self.betas = betas
        self.kind = kind
        self.timesteps = len(betas)
        self.alphas = 1.0 - betas
        self.alphas_cumprod = np.cumprod(self.alphas)
        self.sqrt_alphas_cumprod = np.sqrt(self.alphas_cumprod)
        self.sqrt_one_minus_alphas_cumprod = np.sqrt(1.0 - self.alphas_cumprod)
        # Posterior variance of q(x_{t-1} | x_t, x_0) (DDPM eq. 7):
        #   beta_tilde_t = (1 - ac_{t-1}) / (1 - ac_t) * beta_t
        ac_prev = np.concatenate([[1.0], self.alphas_cumprod[:-1]])
        self.posterior_variance = (
            (1.0 - ac_prev) / (1.0 - self.alphas_cumprod) * betas
        )
        self.posterior_variance[0] = 0.0
        # Original timestep index each entry of this schedule stands
        # for (identity for a full schedule; the strided indices for a
        # subsampled one). The denoiser is conditioned on the original
        # timestep, so sampling must pass these, not 0..len-1.
        self.orig_timesteps = np.arange(self.timesteps)

    def q_sample(self, x0: np.ndarray, t: np.ndarray,
                 noise: np.ndarray | None = None,
                 rng: np.random.Generator | None = None) -> np.ndarray:
        """Sample x_t ~ q(x_t | x_0) in closed form.

        ``t`` is an integer array of shape (N,) with 0 <= t < timesteps.
        At t = 0 the sample is (near-)identical to x_0; at t = T - 1 it
        is (near-)pure noise.
        """
        x0 = np.asarray(x0, dtype=np.float64)
        t = np.asarray(t, dtype=np.int64)
        if noise is None:
            if rng is None:
                raise ValueError("q_sample needs noise or an rng")
            noise = rng.standard_normal(x0.shape)
        a = self.sqrt_alphas_cumprod[t][:, None]
        b = self.sqrt_one_minus_alphas_cumprod[t][:, None]
        return a * x0 + b * noise

    def subsample(self, steps: int) -> "Schedule":
        """A coarser schedule that visits ``steps`` of the timesteps.

        Used for the sampling-steps ablation: the same trained denoiser
        is run with fewer reverse steps by jumping between evenly spaced
        timesteps. The effective betas are derived from the ratios of
        the cumulative alphas, so the marginals q(x_t | x_0) still match.
        """
        if steps < 1 or steps > self.timesteps:
            raise ValueError("steps must be in [1, timesteps]")
        idx = np.unique(np.linspace(0, self.timesteps - 1, steps).round().astype(int))
        ac = self.alphas_cumprod[idx]
        ac_prev = np.concatenate([[1.0], ac[:-1]])
        betas = 1.0 - ac / ac_prev
        betas = np.clip(betas, 1e-6, 0.999999)
        sub = Schedule(betas, kind=f"{self.kind}-sub{len(idx)}")
        sub.orig_timesteps = idx
        return sub


def linear_schedule(timesteps: int = 100, beta_start: float = 1e-4,
                    beta_end: float = 0.02) -> Schedule:
    """The original DDPM linear beta schedule."""
    betas = np.linspace(beta_start, beta_end, timesteps, dtype=np.float64)
    return Schedule(betas, kind="linear")


def cosine_schedule(timesteps: int = 100, s: float = 0.008) -> Schedule:
    """The cosine schedule of Nichol & Dhariwal (2021).

    alphas_cumprod_t = cos^2( ((t / T + s) / (1 + s)) * pi / 2 ),
    normalised so alphas_cumprod_0 = 1, then clipped so no beta
    exceeds 0.999.
    """
    steps = timesteps + 1
    x = np.linspace(0, timesteps, steps, dtype=np.float64)
    ac = np.cos(((x / timesteps) + s) / (1 + s) * math.pi / 2) ** 2
    ac = ac / ac[0]
    betas = 1.0 - ac[1:] / ac[:-1]
    betas = np.clip(betas, 1e-4, 0.999)
    return Schedule(betas, kind="cosine")
