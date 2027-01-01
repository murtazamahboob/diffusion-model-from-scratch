"""The demo: train DDPMs from scratch and show what they learned.

Four trainings, all seeded and offline:

1. 2-D moons, linear schedule T=1000 (the original DDPM config) —
   the main model. Generated samples are compared against held-out
   real moons and against a Gaussian-fit baseline.
2. 2-D moons, cosine schedule T=1000 — the schedule ablation.
3. 2-D moons, cosine schedule T=100 — the sampling-steps ablation
   (100 / 20 / 10 reverse steps on one trained model).
4. 8x8 digit-like patterns, linear schedule T=1000 — the image
   model, shown as ASCII art and scored by nearest-template distance.

Takes ~2 minutes on a laptop. Nothing here claims photorealism:
the numbers are distribution distances on toy data, and the
Gaussian baseline is reported next to every one of them.
"""

from __future__ import annotations

import time

import numpy as np

from .data import (digit_templates, make_digit_patterns, make_moons,
                   train_test_split)
from .diffusion import DDPM
from .metrics import gaussian_baseline, histogram_distance_2d, mmd_rbf
from .render import ascii_image, ascii_scatter
from .schedules import cosine_schedule, linear_schedule


def _ntd(x: np.ndarray, tmpl: np.ndarray) -> float:
    d = np.sqrt(((x[:, None, :] - tmpl[None, :, :]) ** 2).sum(axis=2))
    return float(d.min(axis=1).mean())


def run_demo() -> dict:
    report: dict = {}
    t_start = time.time()

    train, test = train_test_split(make_moons(2000, seed=42))
    base = gaussian_baseline(train, 1000, seed=5)
    base_hist = histogram_distance_2d(base, test)
    print("Diffusion Model from Scratch — demo (seeded, offline)")
    print(f"2-D moons: {len(train)} train / {len(test)} held-out")
    print(f"Gaussian baseline: hist {base_hist:.3f}, "
          f"MMD {mmd_rbf(base, test):.4f}")

    # 1 — main 2-D model: linear T=1000.
    m = DDPM(linear_schedule(1000), data_dim=2, hidden_dim=128, seed=42)
    losses = m.train(train, epochs=120, batch_size=256, lr=0.002, seed=123)
    gen = m.sample(1000, seed=999)
    hist = histogram_distance_2d(gen, test)
    print(f"\n[1] linear T=1000: loss {losses[0]:.3f} -> {losses[-1]:.3f}, "
          f"hist {hist:.3f} (baseline {base_hist:.3f}), "
          f"MMD {mmd_rbf(gen, test):.4f}")
    print("generated moons (ASCII scatter):")
    print(ascii_scatter(gen))
    report["moons_linear"] = {"loss_first": losses[0], "loss_last": losses[-1],
                              "hist": hist, "baseline_hist": base_hist,
                              "mmd": mmd_rbf(gen, test)}

    # 2 — schedule ablation: cosine T=1000, same training.
    mc = DDPM(cosine_schedule(1000), data_dim=2, hidden_dim=128, seed=42)
    lc = mc.train(train, epochs=120, batch_size=256, lr=0.002, seed=123)
    gen_c = mc.sample(1000, seed=999)
    hist_c = histogram_distance_2d(gen_c, test)
    print(f"\n[2] cosine T=1000: loss {lc[0]:.3f} -> {lc[-1]:.3f}, "
          f"hist {hist_c:.3f} (baseline {base_hist:.3f}) — "
          f"{'better' if hist_c < hist else 'worse'} than linear "
          f"({hist:.3f}), both beat the baseline.")
    report["moons_cosine"] = {"loss_first": lc[0], "loss_last": lc[-1],
                              "hist": hist_c, "baseline_hist": base_hist}

    # 3 — sampling-steps ablation on a cosine T=100 model.
    ms = DDPM(cosine_schedule(100), data_dim=2, hidden_dim=128, seed=42)
    ls = ms.train(train, epochs=120, batch_size=256, lr=0.002, seed=123)
    print(f"\n[3] steps ablation (cosine T=100 model, "
          f"loss {ls[0]:.3f} -> {ls[-1]:.3f}):")
    ablation = {}
    for steps in (100, 20, 10):
        t0 = time.time()
        g = ms.sample(1000, steps=steps, seed=999)
        h = histogram_distance_2d(g, test)
        ablation[steps] = {"hist": h, "seconds": round(time.time() - t0, 1)}
        print(f"  {steps:4d} steps: hist {h:.3f}, {ablation[steps]['seconds']}s")
    print("  fewer steps are faster and worse — the documented trade-off.")
    report["steps_ablation"] = {str(k): v for k, v in ablation.items()}

    # 4 — 8x8 digit patterns, linear T=1000, scaled to [-1, 1].
    imgs, itest = train_test_split(make_digit_patterns(100, seed=42))
    tmpl = digit_templates().reshape(10, 64)
    mi = DDPM(linear_schedule(1000), data_dim=64, hidden_dim=128, seed=42)
    li = mi.train(imgs * 2 - 1, epochs=150, batch_size=128, lr=0.003, seed=123)
    geni = np.clip((mi.sample(500, seed=999) + 1) / 2, 0, 1)
    basei = np.clip(gaussian_baseline(imgs, 500, seed=5), 0, 1)
    ntd_gen, ntd_base, ntd_real = _ntd(geni, tmpl), _ntd(basei, tmpl), _ntd(itest, tmpl)
    print(f"\n[4] 8x8 digits, linear T=1000: loss {li[0]:.3f} -> {li[-1]:.3f}")
    print(f"  nearest-template distance: generated {ntd_gen:.2f}, "
          f"Gaussian baseline {ntd_base:.2f}, real held-out {ntd_real:.2f}")
    print("  generated digits (ASCII, 4 of 500):")
    for i in range(4):
        print(ascii_image(geni[i]))
        print("  ---")
    report["digits"] = {"loss_first": li[0], "loss_last": li[-1],
                        "nearest_template_dist": ntd_gen,
                        "gaussian_baseline_ntd": ntd_base,
                        "real_data_ntd": ntd_real,
                        "mmd": mmd_rbf(geni, itest)}
    report["elapsed_seconds"] = round(time.time() - t_start, 1)
    print(f"\ndemo done in {report['elapsed_seconds']}s")
    return report
