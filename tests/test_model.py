"""Tests for the denoiser: embeddings, gradients, training, save/load."""

import numpy as np

from diffmodel.model import Denoiser, time_embedding


def test_time_embedding_shape_and_determinism():
    t = np.array([0, 1, 50, 99])
    e1 = time_embedding(t)
    e2 = time_embedding(t)
    assert e1.shape == (4, 16)
    assert np.array_equal(e1, e2)
    # Different timesteps get different embeddings.
    assert not np.allclose(e1[0], e1[1])
    # Embeddings are bounded (sin/cos).
    assert np.all(np.abs(e1) <= 1.0 + 1e-12)


def test_gradient_matches_finite_differences():
    rng = np.random.default_rng(0)
    net = Denoiser(data_dim=2, hidden_dim=4, seed=0)
    x = rng.standard_normal((3, 2))
    t = np.array([0, 5, 9])
    noise = rng.standard_normal((3, 2))
    _, grads = net.loss_and_grads(x, t, noise)
    for k, g in grads.items():
        idxs = [(0, 0), (-1, -1)] if g.ndim == 2 else [(0,), (-1,)]
        for idx in idxs:
            orig = net.params[k][idx]
            net.params[k][idx] = orig + 1e-6
            lp, _ = net.loss_and_grads(x, t, noise)
            net.params[k][idx] = orig - 1e-6
            lm, _ = net.loss_and_grads(x, t, noise)
            net.params[k][idx] = orig
            num = (lp - lm) / 2e-6
            assert abs(num - g[idx]) < 1e-4 * max(abs(g[idx]), 1e-6)


def test_loss_decreases_with_training_steps():
    rng = np.random.default_rng(3)
    net = Denoiser(data_dim=2, hidden_dim=32, seed=1)
    from diffmodel.model import Adam
    from diffmodel.schedules import cosine_schedule
    sched = cosine_schedule(20)
    x0 = rng.standard_normal((64, 2))
    opt = Adam(net.params, lr=0.005)
    first = None
    last = None
    for step in range(60):
        t = rng.integers(0, 20, size=64)
        eps = rng.standard_normal((64, 2))
        xt = sched.q_sample(x0, t, noise=eps)
        loss, grads = net.loss_and_grads(xt, t, eps)
        opt.step(net.params, grads)
        first = loss if first is None else first
        last = loss
    assert last < 0.7 * first


def test_save_load_round_trip():
    net = Denoiser(data_dim=3, hidden_dim=8, seed=7)
    state = net.save()
    net2 = Denoiser(data_dim=3, hidden_dim=8, seed=123)
    net2.load(state)
    for k in net.params:
        assert np.array_equal(net.params[k], net2.params[k])
