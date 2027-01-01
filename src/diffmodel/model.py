"""The denoiser: a time-conditioned MLP trained to predict added noise.

Architecture (all from scratch in NumPy):

    t -> sinusoidal embedding (fixed, 16 dims, no learned weights)
    [x (D), t_emb (16)] -> Linear -> ReLU -> Linear -> ReLU -> Linear -> eps_hat (D)

The network is trained on the DDPM objective: given ``x_t`` (a noised
sample) and ``t``, predict the noise ``eps`` that was added. The loss
is plain mean-squared error. Backpropagation is written by hand and
verified against finite differences in the test suite. Training uses
minibatch Adam implemented from scratch.

Everything is seeded through one ``numpy.random.Generator`` stream, so
two runs with the same seed produce bit-identical weights.
"""

from __future__ import annotations

import math

import numpy as np

TIME_EMB_DIM = 16


def time_embedding(t: np.ndarray, dim: int = TIME_EMB_DIM) -> np.ndarray:
    """Sinusoidal timestep embedding, shape (N, dim).

    Half the dims are sin, half cos, at geometrically spaced
    frequencies — the same construction as the original Transformer
    positional encoding, applied to the diffusion timestep.
    """
    t = np.asarray(t, dtype=np.float64)
    half = dim // 2
    freqs = np.exp(-math.log(10000.0) * np.arange(half) / max(half - 1, 1))
    angles = t[:, None] * freqs[None, :]
    return np.concatenate([np.sin(angles), np.cos(angles)], axis=1)


class Adam:
    """Adam optimizer over a dict of parameter arrays."""

    def __init__(self, params: dict[str, np.ndarray], lr: float = 0.002,
                 beta1: float = 0.9, beta2: float = 0.999, eps: float = 1e-8):
        self.lr, self.beta1, self.beta2, self.eps = lr, beta1, beta2, eps
        self.m = {k: np.zeros_like(v) for k, v in params.items()}
        self.v = {k: np.zeros_like(v) for k, v in params.items()}
        self.t = 0

    def step(self, params: dict[str, np.ndarray], grads: dict[str, np.ndarray]) -> None:
        self.t += 1
        b1, b2 = self.beta1, self.beta2
        for k in params:
            g = grads[k]
            self.m[k] = b1 * self.m[k] + (1 - b1) * g
            self.v[k] = b2 * self.v[k] + (1 - b2) * g * g
            m_hat = self.m[k] / (1 - b1 ** self.t)
            v_hat = self.v[k] / (1 - b2 ** self.t)
            params[k] -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)


class Denoiser:
    """Time-conditioned MLP that predicts the noise added to ``x_t``."""

    def __init__(self, data_dim: int, hidden_dim: int = 128,
                 time_emb_dim: int = TIME_EMB_DIM, seed: int = 42):
        self.data_dim = data_dim
        self.hidden_dim = hidden_dim
        self.time_emb_dim = time_emb_dim
        rng = np.random.default_rng(seed)
        in_dim = data_dim + time_emb_dim

        def xavier(fan_in: int, fan_out: int) -> np.ndarray:
            scale = math.sqrt(2.0 / (fan_in + fan_out))
            return rng.normal(0.0, scale, size=(fan_in, fan_out))

        self.params: dict[str, np.ndarray] = {
            "W1": xavier(in_dim, hidden_dim), "b1": np.zeros(hidden_dim),
            "W2": xavier(hidden_dim, hidden_dim), "b2": np.zeros(hidden_dim),
            "W3": xavier(hidden_dim, data_dim), "b3": np.zeros(data_dim),
        }
        self._rng = rng
        self._cache: dict[str, np.ndarray] = {}

    def forward(self, x: np.ndarray, t: np.ndarray) -> np.ndarray:
        """Predict the noise, shape (N, data_dim)."""
        p = self.params
        inp = np.concatenate([x, time_embedding(t, self.time_emb_dim)], axis=1)
        h1_pre = inp @ p["W1"] + p["b1"]
        h1 = np.maximum(h1_pre, 0.0)
        h2_pre = h1 @ p["W2"] + p["b2"]
        h2 = np.maximum(h2_pre, 0.0)
        out = h2 @ p["W3"] + p["b3"]
        self._cache = {"inp": inp, "h1_pre": h1_pre, "h1": h1,
                       "h2_pre": h2_pre, "h2": h2}
        return out

    def loss_and_grads(self, x: np.ndarray, t: np.ndarray,
                       noise: np.ndarray) -> tuple[float, dict[str, np.ndarray]]:
        """MSE loss between predicted and true noise, plus its gradients."""
        pred = self.forward(x, t)
        n, d = noise.shape
        diff = pred - noise
        loss = float(np.mean(diff ** 2))
        # d loss / d pred = 2 * diff / (n * d)
        dout = 2.0 * diff / (n * d)
        p = self.params
        c = self._cache
        grads: dict[str, np.ndarray] = {}
        grads["W3"] = c["h2"].T @ dout
        grads["b3"] = dout.sum(axis=0)
        dh2 = dout @ p["W3"].T
        dh2[c["h2_pre"] <= 0.0] = 0.0
        grads["W2"] = c["h1"].T @ dh2
        grads["b2"] = dh2.sum(axis=0)
        dh1 = dh2 @ p["W2"].T
        dh1[c["h1_pre"] <= 0.0] = 0.0
        grads["W1"] = c["inp"].T @ dh1
        grads["b1"] = dh1.sum(axis=0)
        return loss, grads

    def save(self) -> dict:
        """Weights as plain JSON-able lists (floats)."""
        return {k: v.tolist() for k, v in self.params.items()}

    def load(self, state: dict) -> None:
        for k, v in state.items():
            self.params[k] = np.asarray(v, dtype=np.float64)
