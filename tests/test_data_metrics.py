"""Tests for data generation and evaluation metrics."""

import numpy as np

from diffmodel.data import (digit_templates, make_digit_patterns,
                            make_moons, make_rings, train_test_split)
from diffmodel.metrics import (gaussian_baseline, histogram_distance_2d,
                               mmd_rbf)


def test_moons_shape_and_range():
    x = make_moons(500, seed=1)
    assert x.shape == (500, 2)
    assert np.all(np.abs(x) < 2.5)
    # Deterministic for a seed.
    assert np.array_equal(x, make_moons(500, seed=1))
    assert not np.array_equal(x, make_moons(500, seed=2))


def test_rings_are_two_radii():
    x = make_rings(1000, seed=1)
    assert x.shape == (1000, 2)
    r = np.sqrt((x ** 2).sum(axis=1))
    # Two clusters of radii, near 0.5 and 1.2.
    assert np.abs(np.median(r[r < 0.85]) - 0.5) < 0.05
    assert np.abs(np.median(r[r >= 0.85]) - 1.2) < 0.05


def test_digit_templates_and_patterns():
    t = digit_templates()
    assert t.shape == (10, 8, 8)
    assert set(np.unique(t)) <= {0.0, 1.0}
    x = make_digit_patterns(20, seed=1)
    assert x.shape == (200, 64)
    assert np.all((x >= 0.0) & (x <= 1.0))
    # No digit template is empty or full.
    assert np.all(t.sum(axis=(1, 2)) > 5)
    assert np.all(t.sum(axis=(1, 2)) < 60)


def test_train_test_split_sizes_and_disjoint():
    x = np.arange(100).reshape(100, 1)
    tr, te = train_test_split(x, test_frac=0.2, seed=7)
    assert len(tr) == 80 and len(te) == 20
    assert len(set(tr[:, 0]) & set(te[:, 0])) == 0


def test_mmd_identical_samples_near_zero():
    rng = np.random.default_rng(0)
    x = rng.standard_normal((200, 2))
    assert mmd_rbf(x, x.copy()) < 1e-9


def test_mmd_sees_a_shift():
    rng = np.random.default_rng(0)
    x = rng.standard_normal((200, 2))
    y = rng.standard_normal((200, 2))
    z = rng.standard_normal((200, 2)) + np.array([3.0, 0.0])
    assert mmd_rbf(x, z) > 5 * mmd_rbf(x, y)


def test_histogram_distance_properties():
    rng = np.random.default_rng(0)
    x = rng.standard_normal((500, 2))
    assert histogram_distance_2d(x, x.copy()) == 0.0
    y = rng.standard_normal((500, 2)) + np.array([1.5, 0.0])
    assert histogram_distance_2d(x, y) > 0.5


def test_gaussian_baseline_matches_moments():
    rng = np.random.default_rng(0)
    x = rng.standard_normal((500, 2)) * np.array([2.0, 0.5]) + np.array([1.0, -1.0])
    g = gaussian_baseline(x, 500, seed=1)
    assert g.shape == (500, 2)
    assert np.allclose(g.mean(axis=0), x.mean(axis=0), atol=0.3)
