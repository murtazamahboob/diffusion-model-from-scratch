"""Seeded correctness benchmark: six gates the model must pass.

Every gate is deterministic (fixed seeds) and honest about what it
proves — a gate that only checks the code runs is labelled as such;
the quality gates compare generated samples against held-out real
data and against a Gaussian-fit baseline, never against a straw man.

Gates:
  1. forward endpoints — q(x_0) is (near-)identity, q(x_T) is
     (near-)pure noise (correlation with x_0 below 0.2).
  2. gradient check — hand-written backprop matches finite
     differences on a tiny network (relative error < 1e-4).
  3. loss decreases — 10 epochs of training cut the MSE loss.
  4. 2-D quality — cosine T=100 model, 120 epochs: histogram
     distance to held-out moons below 0.85 and below the Gaussian
     baseline's distance.
  5. determinism — same-seed sampling is bit-identical.
  6. steps ablation — 10-step sampling is worse than full-chain
     sampling on the same model (histogram distance higher), while
     still beating the Gaussian baseline.
"""

from __future__ import annotations

import numpy as np

from .data import digit_templates, make_digit_patterns, make_moons, train_test_split
from .diffusion import DDPM
from .metrics import gaussian_baseline, histogram_distance_2d, mmd_rbf
from .model import Denoiser
from .schedules import cosine_schedule, linear_schedule


def _grad_check() -> float:
    rng = np.random.default_rng(0)
    net = Denoiser(data_dim=2, hidden_dim=4, seed=0)
    x = rng.standard_normal((3, 2))
    t = np.array([0, 5, 9])
    noise = rng.standard_normal((3, 2))
    _, grads = net.loss_and_grads(x, t, noise)
    worst = 0.0
    for k, g in grads.items():
        for idx in np.ndindex(g.shape):
            orig = net.params[k][idx]
            net.params[k][idx] = orig + 1e-6
            lp, _ = net.loss_and_grads(x, t, noise)
            net.params[k][idx] = orig - 1e-6
            lm, _ = net.loss_and_grads(x, t, noise)
            net.params[k][idx] = orig
            num = (lp - lm) / 2e-6
            den = max(abs(g[idx]), 1e-8)
            worst = max(worst, abs(num - g[idx]) / den)
    return float(worst)


def run_benchmark() -> dict:
    results: dict = {"gates": {}}

    # Gate 1 — forward endpoints (linear T=1000, the demo schedule).
    sched = linear_schedule(1000)
    rng = np.random.default_rng(0)
    x0 = rng.standard_normal((200, 2))
    xt0 = sched.q_sample(x0, np.zeros(200, dtype=int), noise=np.zeros((200, 2)))
    xtT = sched.q_sample(x0, np.full(200, 999, dtype=int), rng=rng)
    corr = float(np.corrcoef(xtT[:, 0], x0[:, 0])[0, 1])
    g1 = float(np.max(np.abs(xt0 - x0))) < 1e-3 and abs(corr) < 0.2
    results["gates"]["forward_endpoints"] = {
        "passed": bool(g1), "t0_max_err": float(np.max(np.abs(xt0 - x0))),
        "tT_corr_with_x0": corr}

    # Gate 2 — gradient check.
    err = _grad_check()
    results["gates"]["gradient_check"] = {"passed": bool(err < 1e-4),
                                          "worst_rel_err": err}

    # Gate 3 — loss decreases (2-D moons, tiny run).
    train, test = train_test_split(make_moons(2000, seed=42))
    m = DDPM(cosine_schedule(100), data_dim=2, hidden_dim=128, seed=42)
    losses = m.train(train, epochs=10, batch_size=256, lr=0.002, seed=123)
    g3 = losses[-1] < 0.9 * losses[0]
    results["gates"]["loss_decreases"] = {
        "passed": bool(g3), "first_loss": losses[0], "last_loss": losses[-1]}

    # Gate 4 — 2-D quality (cosine T=100, 120 epochs).
    m = DDPM(cosine_schedule(100), data_dim=2, hidden_dim=128, seed=42)
    losses = m.train(train, epochs=120, batch_size=256, lr=0.002, seed=123)
    gen = m.sample(1000, seed=999)
    base = gaussian_baseline(train, 1000, seed=5)
    hist = histogram_distance_2d(gen, test)
    hist_base = histogram_distance_2d(base, test)
    g4 = hist < 0.85 and hist < hist_base
    results["gates"]["moons_quality"] = {
        "passed": bool(g4), "hist_distance": hist,
        "gaussian_baseline_hist": hist_base,
        "mmd": mmd_rbf(gen, test), "final_loss": losses[-1]}

    # Gate 5 — determinism.
    a = m.sample(50, seed=999)
    b = m.sample(50, seed=999)
    g5 = bool(np.array_equal(a, b))
    results["gates"]["deterministic_sampling"] = {"passed": g5}

    # Gate 6 — steps ablation on the same model.
    hist_full = histogram_distance_2d(m.sample(1000, seed=999), test)
    hist_10 = histogram_distance_2d(m.sample(1000, steps=10, seed=999), test)
    g6 = hist_10 > hist_full and hist_10 < hist_base
    results["gates"]["steps_ablation"] = {
        "passed": bool(g6), "hist_100_steps": hist_full,
        "hist_10_steps": hist_10, "gaussian_baseline_hist": hist_base}

    # Image model: loss decreases + samples beat the Gaussian baseline
    # on nearest-template distance (linear T=1000, the demo schedule).
    imgs, itest = train_test_split(make_digit_patterns(100, seed=42))
    tmpl = digit_templates().reshape(10, 64)

    def ntd(x: np.ndarray) -> float:
        d = np.sqrt(((x[:, None, :] - tmpl[None, :, :]) ** 2).sum(axis=2))
        return float(d.min(axis=1).mean())

    mi = DDPM(linear_schedule(1000), data_dim=64, hidden_dim=128, seed=42)
    li = mi.train(imgs * 2 - 1, epochs=150, batch_size=128, lr=0.003, seed=123)
    geni = np.clip((mi.sample(500, seed=999) + 1) / 2, 0, 1)
    basei = np.clip(gaussian_baseline(imgs, 500, seed=5), 0, 1)
    ntd_gen, ntd_base, ntd_real = ntd(geni), ntd(basei), ntd(itest)
    g7 = li[-1] < 0.5 * li[0] and ntd_gen < ntd_base
    results["gates"]["digits_quality"] = {
        "passed": bool(g7), "first_loss": li[0], "last_loss": li[-1],
        "nearest_template_dist": ntd_gen,
        "gaussian_baseline_ntd": ntd_base, "real_data_ntd": ntd_real}
    results["all_passed"] = bool(all(
        g["passed"] for g in results["gates"].values()))
    return results
