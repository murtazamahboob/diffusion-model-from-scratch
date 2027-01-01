"""The DDPM: training loop and ancestral sampling.

Training (Ho et al., 2020): repeat — sample a batch ``x_0``, a random
timestep ``t`` per sample, and fresh noise ``eps``; form
``x_t = sqrt(ac_t) * x_0 + sqrt(1 - ac_t) * eps``; train the denoiser
to predict ``eps`` from ``(x_t, t)`` by MSE.

Sampling (ancestral / DDPM): start from pure noise ``x_T`` and run the
reverse chain. At each step the denoiser's noise prediction gives the
reverse mean

    mu_t = (x_t - beta_t / sqrt(1 - ac_t) * eps_hat) / sqrt(alpha_t)

and, for t > 0, fresh noise with the posterior variance is added.
With ``steps < timesteps`` the chain jumps between evenly spaced
timesteps using the subsampled schedule — the ablation that shows
fewer steps is faster but worse.
"""

from __future__ import annotations

import numpy as np

from .model import Adam, Denoiser
from .schedules import Schedule


class DDPM:
    def __init__(self, schedule: Schedule, data_dim: int,
                 hidden_dim: int = 128, seed: int = 42):
        self.schedule = schedule
        self.data_dim = data_dim
        self.denoiser = Denoiser(data_dim, hidden_dim=hidden_dim, seed=seed)
        self._rng = np.random.default_rng(seed + 1)

    def train(self, data: np.ndarray, epochs: int = 100, batch_size: int = 256,
              lr: float = 0.002, seed: int = 123) -> list[float]:
        """Train on ``data`` (N, D); returns per-epoch mean MSE loss."""
        rng = np.random.default_rng(seed)
        opt = Adam(self.denoiser.params, lr=lr)
        n = len(data)
        losses: list[float] = []
        T = self.schedule.timesteps
        for _ in range(epochs):
            perm = rng.permutation(n)
            epoch_loss = 0.0
            nb = 0
            for start in range(0, n, batch_size):
                idx = perm[start:start + batch_size]
                x0 = data[idx]
                t = rng.integers(0, T, size=len(idx))
                eps = rng.standard_normal(x0.shape)
                xt = self.schedule.q_sample(x0, t, noise=eps)
                loss, grads = self.denoiser.loss_and_grads(xt, t, eps)
                opt.step(self.denoiser.params, grads)
                epoch_loss += loss
                nb += 1
            losses.append(epoch_loss / max(nb, 1))
        return losses

    def sample(self, n: int, steps: int | None = None,
               seed: int = 999) -> np.ndarray:
        """Draw ``n`` samples by running the reverse chain.

        ``steps=None`` runs the full chain (one step per timestep).
        Smaller ``steps`` runs the strided ablation chain.
        """
        sched = self.schedule if steps is None else self.schedule.subsample(steps)
        rng = np.random.default_rng(seed)
        x = rng.standard_normal((n, self.data_dim))
        T = sched.timesteps
        for t in range(T - 1, -1, -1):
            # Condition the denoiser on the ORIGINAL timestep this
            # chain step stands for (matters for subsampled chains).
            tt = np.full(n, sched.orig_timesteps[t], dtype=np.int64)
            eps_hat = self.denoiser.forward(x, tt)
            beta = sched.betas[t]
            alpha = sched.alphas[t]
            ac = sched.alphas_cumprod[t]
            mean = (x - beta / np.sqrt(1.0 - ac) * eps_hat) / np.sqrt(alpha)
            if t > 0:
                x = mean + np.sqrt(sched.posterior_variance[t]) * rng.standard_normal(x.shape)
            else:
                x = mean
        return x
