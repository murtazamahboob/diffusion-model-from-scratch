"""Tests for noise schedules."""

import numpy as np

from diffmodel.schedules import cosine_schedule, linear_schedule


def test_linear_betas_monotonic_and_bounded():
    s = linear_schedule(100)
    assert len(s.betas) == 100
    assert np.all(np.diff(s.betas) > 0)
    assert np.all((s.betas > 0) & (s.betas < 1))
    assert np.all(np.diff(s.alphas_cumprod) < 0)


def test_cosine_schedule_endpoints():
    s = cosine_schedule(100)
    # After one step almost no noise has been added yet.
    assert 0.999 < s.alphas_cumprod[0] < 1.0
    # By the last step almost all signal is gone.
    assert s.alphas_cumprod[-1] < 0.01
    assert np.all((s.betas > 0) & (s.betas < 1))


def test_q_sample_t0_is_identity():
    s = linear_schedule(100)
    rng = np.random.default_rng(0)
    x0 = rng.standard_normal((50, 2))
    xt = s.q_sample(x0, np.zeros(50, dtype=int), noise=np.zeros((50, 2)))
    assert np.max(np.abs(xt - x0)) < 1e-3


def test_q_sample_last_step_is_near_pure_noise():
    s = cosine_schedule(100)
    x0 = np.ones((50, 2))
    xt = s.q_sample(x0, np.full(50, 99, dtype=int), noise=np.zeros((50, 2)))
    assert np.max(np.abs(xt)) < 0.05


def test_q_sample_closed_form_matches_definition():
    s = linear_schedule(50)
    rng = np.random.default_rng(1)
    x0 = rng.standard_normal((10, 3))
    eps = rng.standard_normal((10, 3))
    t = np.array([0, 7, 25, 49, 13, 40, 2, 33, 19, 44])
    xt = s.q_sample(x0, t, noise=eps)
    expected = (s.sqrt_alphas_cumprod[t][:, None] * x0
                + s.sqrt_one_minus_alphas_cumprod[t][:, None] * eps)
    assert np.allclose(xt, expected)


def test_subsample_keeps_original_timesteps():
    s = linear_schedule(1000)
    sub = s.subsample(10)
    assert len(sub.betas) == 10
    assert np.all((sub.betas > 0) & (sub.betas < 1))
    assert sub.orig_timesteps[0] == 0
    assert sub.orig_timesteps[-1] == 999
    assert np.all(np.diff(sub.orig_timesteps) > 0)
