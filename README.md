<div align="center">
  <h1>
    <img src="docs/nlb-logo.svg" width="168" alt="NLB"><br>
    Nonlinear Label Budgets<br>How Geometry Determines Prediction Risk
  </h1>

  <p>
    <strong>Xudong&nbsp;Han, Tuo&nbsp;Zhang, Zishang&nbsp;Zhang, Qinlin&nbsp;Yan</strong><br>
    Southern University of Science and Technology
  </p>

  <p>
    <a href="https://arxiv.org/abs/2612.39003"><img src="https://img.shields.io/badge/arXiv-2612.39003-B31B1B?style=flat-square" alt="arXiv:2612.39003"></a>&nbsp;<a href="https://han-xudong.github.io/NLB/"><img src="https://img.shields.io/badge/Project-Page-198F7A?style=flat-square" alt="Project Page"></a>
    <a href="#quick-start"><img src="https://img.shields.io/badge/Python-3.12%2B-3178A6?style=flat-square" alt="Python 3.12 or later"></a>&nbsp;<a href="LICENSE"><img src="https://img.shields.io/badge/License-BSD_3--Clause-087F80?style=flat-square" alt="BSD 3-Clause License"></a>
  </p>

  <p>
    <a href="#results">Results</a> &nbsp;·&nbsp;
    <a href="#quick-start">Quick start</a> &nbsp;·&nbsp;
    <a href="#reproduction">Reproduction</a> &nbsp;·&nbsp;
    <a href="#citation">Citation</a>
  </p>
</div>

Suppose we observe just 80 pixels of a 32 × 32 image. We use the first 16 to choose two weighted sums of the next 64. Together, those sums and the first 16 pixels let us predict the missing 944.

We call the initial observations the *pilot*. A predictor uses them to choose weights and an intercept, then applies that fixed rule to the remaining observations. The **nonlinear label budget** is the size of the pilot.

![The pilot sets the prediction rule. The geometry of the signal determines how risk changes as the pilot grows.](docs/figures/label_budget_overview.png)

## Results

### Prediction on curves and surfaces

In the paper’s Gaussian model, prediction risk falls in steps as the pilot grows. The geometry of the signal determines the height of each step. Our estimator uses local curvature to decide how much weight to give the component perpendicular to the tangent plane.

With 128 pilot labels out of 16,384, curvature shrinkage lowers normalized risk on the product torus from **5.653 to 2.986** compared with tangent projection. The table shows averages over the tested angles for the unit circle, a nonconvex curve and the product torus.

| Readout | Circle | Curve | Torus |
| :--- | ---: | ---: | ---: |
| Tangent projection | 1.881 | 1.751 | 5.653 |
| Corrected tangent | 1.614 | 1.539 | 4.383 |
| Curvature shrinkage | **1.389** | **1.312** | **2.986** |

### Image reconstruction

| Dataset | Pilot-adapted vs. fixed weights<br>Mean MSE reduction (95% CI) | Wins / total |
| :--- | ---: | ---: |
| COIL-20 | 14.83% (10.54–19.10%) | 19/20 |
| COIL-100 | 16.30% (13.81–18.66%) | 94/100 |
| CO3D | 4.38% (3.20–5.63%) | 16/16 |
| MVImgNet RGB 256/80 | 5.97% (4.30–7.73%) | 24/24 |
| MVImgNet RGB 512/80 | 5.45% (4.22–6.74%) | 24/24 |
| MVImgNet RGB 512/320 | 2.89% (1.95–3.95%) | 22/24 |

## Quick start

Install [uv](https://docs.astral.sh/uv/) and run the unit-circle demo. It runs on CPU with Python 3.12 or later and NumPy. No dataset download is needed.

```bash
git clone https://github.com/han-xudong/NLB.git
cd NLB
uv sync --locked
uv run python -m nlb --n 16384 --k 128
```

```text
Unit circle   n=16384   k=128   k/√n=1.000
Curvature shrinkage, finite n     1.35925  (SE 0.00434)
Minimax limit at this ratio       1.33333
```

Try `--k 64` or `--k 256` to change the pilot size while keeping the total label count fixed. The demo samples 50,000 pilots at one angle. The [table reproduction](#reproduction) averages over a grid of angles with 32 pilots per angle, so the estimates differ.

### Use the estimator in Python

Pass the pilot mean to [`circle_readout`](nlb/geometry.py), then apply the returned matrix and intercept to the mean of an independent sample.

```python
import numpy as np
from nlb import circle_readout

pilot = np.array([1.02, -0.09])  # Mean of the first 128 observations
A, b = circle_readout(pilot, n=16384, k=128)

main = np.array([0.99, 0.01])    # Mean of the remaining 16,256 observations
prediction = A @ main + b
print(prediction.round(5))       # [0.99719 0.00937]
```

## Reproduction

**Curves and surfaces.** Run [the simulation](scripts/curvature.py) to reproduce all nine entries in the [first table](#prediction-on-curves-and-surfaces). It uses the paper’s pilot samples at `n = 16384` and `k = 128` and averages over the main-block noise analytically.

```bash
uv run --locked python scripts/curvature.py
```

**Image reconstruction.** [The COIL script](scripts/coil.py) reproduces the first two rows of the [image table](#image-reconstruction). Download [COIL-20](https://www.cs.columbia.edu/CAVE/databases/SLAM_coil-20_coil-100/coil-20/coil-20-proc.zip) or [COIL-100](https://www.cs.columbia.edu/CAVE/databases/SLAM_coil-20_coil-100/coil-100/coil-100.zip) into `data/` and run the corresponding command on the original ZIP file.

```bash
uv run --locked --group images python scripts/coil.py --archive data/coil-20-proc.zip --output outputs/coil20
uv run --locked --group images python scripts/coil.py --archive data/coil-100.zip --output outputs/coil100
```

Each run writes per-object errors to `objects.json` and aggregate statistics to `summary.json`. Use a fresh output directory for each run. For a quick check, append `--objects 1 2`.

Run the tests from the repository root with `uv run python -m unittest discover -s tests`.

## Citation

```bibtex
@misc{han2026nonlinearlabelbudgetsgeometry,
  title         = {Nonlinear Label Budgets: How Geometry Determines Prediction Risk},
  author        = {Xudong Han and Tuo Zhang and Zishang Zhang and Qinlin Yan},
  year          = {2026},
  eprint        = {2612.39003},
  archivePrefix = {arXiv},
  primaryClass  = {cs.LG},
  url           = {https://arxiv.org/abs/2612.39003}
}
```
