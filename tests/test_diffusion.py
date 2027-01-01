"""Tests for the DDPM: training, sampling, determinism, quality."""

import numpy as np

from diffmodel.data import make_moons, train_test_split
from diffmodel.diffusion import DDPM
from diffmodel.metrics import gaussian_baseline, histogram_distance_2d
from diffmodel.schedules import cosine_schedule, linear_schedule


def test_sample_shape_and_no_nans():
    m = DDPM(linear_schedule(50), data_dim=2, hidden_dim=32, seed=0)
    x = m.sample(20, seed=1)
    assert x.shape == (20, 2)
    assert np.all(np.isfinite(x))


def test_sampling_is_deterministic_for_a_seed():
    m = DDPM(cosine_schedule(50), data_dim=2, hidden_dim=32, seed=0)
    a = m.sample(30, seed=42)
    b = m.sample(30, seed=42)
    assert np.array_equal(a, b)
    c = m.sample(30, seed=43)
    assert not np.array_equal(a, c)


def test_subsampled_sampling_runs_and_is_deterministic():
    m = DDPM(cosine_schedule(100), data_dim=2, hidden_dim=32, seed=0)
    a = m.sample(30, steps=10, seed=7)
    b = m.sample(30, steps=10, seed=7)
    assert a.shape == (30, 2)
    assert np.array_equal(a, b)
    assert np.all(np.isfinite(a))


def test_trained_model_beats_gaussian_baseline_on_moons():
    train, test = train_test_split(make_moons(2000, seed=42))
    m = DDPM(cosine_schedule(100), data_dim=2, hidden_dim=128, seed=42)
    losses = m.train(train, epochs=120, batch_size=256, lr=0.002, seed=123)
    assert losses[-1] < 0.5 * losses[0]
    gen = m.sample(1000, seed=999)
    hist = histogram_distance_2d(gen, test)
    base = gaussian_baseline(train, 1000, seed=5)
    hist_base = histogram_distance_2d(base, test)
    assert hist < 0.85, f"hist {hist:.3f} too high"
    assert hist < hist_base, f"hist {hist:.3f} not better than baseline {hist_base:.3f}"
