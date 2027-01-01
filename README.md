# Diffusion Model from Scratch

A Denoising Diffusion Probabilistic Model (DDPM) built from scratch in
pure NumPy (no PyTorch, no TensorFlow, no API key, fully offline): a
time-conditioned MLP denoiser learns to reverse a gradual noising
process, and generates new samples by iterative denoising from pure
noise. It trains on synthetic data generated entirely in code — 2-D
moons and 8×8 digit-like patterns — no dataset download.

Every number in this README comes from the seeded demo
(`python examples/demo.py`); re-running it reproduces them exactly.

## Why this project is different

- **Not a VAE, not a Transformer.** #39 VAE Image Generator decodes
  one latent sample in a single pass; #40 Transformer from Scratch
  models sequences and generates nothing visual. This is a DDPM: it
  learns to reverse a noising process over many timesteps and
  generates by iterative denoising from pure noise.
- **The forward process in closed form.** Any timestep can be sampled
  in one step — `q(x_t | x_0)` is a Gaussian with known mean and
  variance — and the test suite checks both endpoints: `t = 0` is
  (near-)identical to `x_0`, `t = T - 1` is (near-)pure noise.
- **Gradients you can check.** Backpropagation through the
  time-conditioned MLP is written by hand, and the test suite verifies
  it against finite differences on a tiny network (worst relative
  error 1.1e-06).
- **Two honest baselines, reported either way.** Every generated set
  is scored next to a Gaussian fit to the training data (mean +
  covariance) — a model that cannot beat "one blob" has learned
  nothing about the shape. MMD is reported too, but the gates use
  the more discriminating metrics: 2-D histogram distance for the
  moons, nearest-template distance for the digits.
- **Two ablations, not one claim.** A schedule ablation (linear vs
  cosine, both T=1000) and a sampling-steps ablation (100 / 20 / 10
  reverse steps on one trained model) are printed with their numbers.
- **Deterministic end to end.** One seeded RNG stream drives data,
  weight init, batch order, and sampling noise. The demo report is
  byte-identical across two fresh-venv runs (timing fields aside) —
  tested.

## Quick start

```bash
python -m venv .venv
.venv/bin/pip install -r requirements.txt   # numpy + pytest
.venv/bin/python -m pytest                  # run the test suite (24 tests)
python examples/demo.py                     # run the demo (~30 s)
```

Or use the CLI directly (after `pip install -e .`, or with `src` on
`PYTHONPATH`):

```bash
diffmodel demo         # trains 4 models, writes outputs/demo_report.json
diffmodel benchmark    # seeded correctness benchmark (7 gates)
```

## Example output

```text
Diffusion Model from Scratch — demo (seeded, offline)
2-D moons: 1600 train / 400 held-out
Gaussian baseline: hist 0.989, MMD 0.0049

[1] linear T=1000: loss 0.805 -> 0.201, hist 0.771 (baseline 0.989), MMD 0.0026
[2] cosine T=1000: loss 0.869 -> 0.371, hist 0.735 (baseline 0.989) — better than linear (0.771), both beat the baseline.

[3] steps ablation (cosine T=100 model, loss 0.838 -> 0.364):
   100 steps: hist 0.694, 0.5s
    20 steps: hist 0.728, 0.2s
    10 steps: hist 0.826, 0.0s
  fewer steps are faster and worse — the documented trade-off.

[4] 8x8 digits, linear T=1000: loss 1.063 -> 0.209
  nearest-template distance: generated 2.12, Gaussian baseline 2.60, real held-out 1.67
```

The benchmark (`diffmodel benchmark`) checks 7 gates: forward-process
endpoints, the gradient check, loss decreasing, moons quality
(hist 0.694 < 0.85 and < baseline 0.989), deterministic sampling,
the steps ablation (10 steps worse than 100, still better than the
baseline), and digits quality (nearest-template distance 2.12 <
baseline 2.60).

## What the model actually learned — and what it did not

- **Moons:** generated samples recover the two arcs (see the ASCII
  scatter in the demo output). Histogram distance 0.69–0.77 against
  0.49 for real-vs-real and 0.99 for the Gaussian baseline — clearly
  better than one blob, clearly not the real distribution.
- **Digits:** generated 8×8 patterns sit closer to a real digit
  template (distance 2.12) than Gaussian-fit samples do (2.60), but
  they are noisy, blurry digit-like blobs — not clean digits. The
  demo prints four of them as ASCII art so you can judge for
  yourself. Nothing here claims photorealism or real-image quality.
- **A finding from building it:** a short chain with a cosine
  schedule concentrates the noising into a few huge late betas
  (β₉₉ ≈ 0.76 at T=100), and the reverse chain then drowns the
  signal in fresh noise — reversing from t=99 recovers almost
  nothing (nearest-template distance 4.29 vs 1.67 real), while
  reversing from t=20 recovers the input almost exactly (1.63).
  That is why the main models use T=1000, where the largest beta is
  0.02; the T=100 model is kept only for the fast steps ablation.

## How it works

- **Schedules** (`src/diffmodel/schedules.py`): linear
  (β = 1e-4 → 0.02, the original DDPM schedule) and cosine
  (Nichol & Dhariwal, 2021). Both expose `alphas_cumprod`, the
  posterior variance, closed-form `q_sample`, and `subsample()` for
  the steps ablation (effective betas from cumulative-alpha ratios,
  with the denoiser still conditioned on the original timestep).
- **Denoiser** (`src/diffmodel/model.py`): sinusoidal timestep
  embedding (16 dims) concatenated to the input, two ReLU hidden
  layers, hand-written backprop, minibatch Adam from scratch.
- **DDPM** (`src/diffmodel/diffusion.py`): training loop (sample
  batch, random `t`, fresh noise, MSE on the predicted noise) and
  ancestral sampling with the DDPM reverse mean and posterior
  variance.
- **Data** (`src/diffmodel/data.py`): two moons, two rings, and ten
  hand-drawn 8×8 digit templates with pixel jitter — all synthetic.
- **Metrics** (`src/diffmodel/metrics.py`): RBF-kernel MMD (median
  heuristic), 2-D histogram distance, Gaussian-fit baseline.

## Project layout

```text
diffusion-model-from-scratch/
├── README.md  LICENSE  pyproject.toml  requirements.txt
├── examples/demo.py            # thin runner for the demo
├── src/diffmodel/
│   ├── __init__.py  __main__.py  cli.py      # `diffmodel` entry point
│   ├── schedules.py  model.py  diffusion.py  # the DDPM
│   ├── data.py  metrics.py  render.py        # data, evaluation, ASCII art
│   ├── demo.py  benchmark.py                 # demo + 7-gate benchmark
└── tests/                      # 24 tests (schedules, model, diffusion,
                                #   data/metrics, benchmark + CLI)
```

## Honest limitations

- Toy data only: two moons and 8×8 digit-like patterns prove the
  diffusion machinery correct; they say nothing about real images.
- The denoiser is a plain MLP on flattened pixels — no U-Net, no
  attention, no conditioning beyond the timestep.
- Sampling is ancestral DDPM (1000 steps); no DDIM/fast sampler is
  implemented — the steps ablation shows what fewer steps cost.
- All results are for the bundled seeds; different seeds move the
  histogram distance by ~±0.05.
