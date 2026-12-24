"""Reproduce the matched rank-two comparison from the official COIL archives."""

import argparse
import hashlib
import io
import json
import os
from pathlib import Path
from zipfile import ZipFile

# The many small matrix products run faster with one BLAS thread.
for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
from PIL import Image

# The archive identifies the cohort even if the user has renamed the file.
ARCHIVES = {
    "517c5594820eb40066ba0ff6842e7f09392bf7fde849bf9cb9c28445b0f29e88": 20,
    "fcb4b8b01c0778f416d8d7a09f45082c4f7075cc74743dcddd5c44307bd4afe7": 100,
}


SOURCE = np.arange(0, 72, 2)
TEST = np.arange(3, 72, 4)
MASKS = []
for seed in [20261020, 20261021, 20261022]:
    ids = np.random.default_rng(seed).choice(1024, 80, replace=False)
    MASKS.append((ids[:16], ids[16:], np.setdiff1d(np.arange(1024), ids)))


def images(archive, size, obj, poses):
    result = []
    for pose in poses:
        name = (
            f"coil-100/obj{obj}__{5 * pose}.png"
            if size == 100
            else f"coil-20-proc/obj{obj}__{pose}.png"
        )
        with Image.open(io.BytesIO(archive.read(name))) as im:
            gray = np.asarray(im.convert("L"), dtype=float)
        result.append(gray.reshape(32, 4, 32, 4).mean(axis=(1, 3)).ravel() / 255)
    return np.stack(result)


def features(angles, degree):
    return np.column_stack(
        [np.ones(len(angles))]
        + [f(h * angles) for h in range(1, degree + 1) for f in [np.cos, np.sin]]
    )


def posterior(z, coef, phi, positions, variance):
    templates = phi @ coef[:, positions]
    logits = -(
        np.square(z).sum(axis=1)[:, None]
        + np.square(templates).sum(axis=1)[None]
        - 2 * z @ templates.T
    ) / (2 * variance)
    probs = np.exp(logits - logits.max(axis=1, keepdims=True))
    probs /= probs.sum(axis=1, keepdims=True)
    mean = probs @ phi
    return probs, mean


def conditional_moments(z, coef, phi, positions, variance):
    probs, mean = posterior(z, coef, phi, positions, variance)
    cov = np.einsum("nk,ka,kb->nab", probs, phi, phi) - np.einsum(
        "na,nb->nab", mean, mean
    )
    return mean, (cov + cov.transpose(0, 2, 1)) / 2


def reduced_readout(V, coef, main, target, variance, rank):
    # Thin QR preserves the exact full-image Frobenius objective.
    Q, R = np.linalg.qr(coef[:, target].T, mode="reduced")
    CM = coef[:, main]
    S = CM.T @ V @ CM + variance * np.eye(len(main))
    S = (S + S.T) / 2
    eig, vec = np.linalg.eigh(S)
    assert eig.min() > 0
    ih = (vec / np.sqrt(eig)) @ vec.T
    T = R @ V @ CM @ ih
    u, s, vh = np.linalg.svd(T, full_matrices=False)
    r = min(rank, len(s))
    L = ((u[:, :r] * s[:r]) @ vh[:r]) @ ih
    return Q, L


def fit_fourier(source, degree=9):
    design = features(SOURCE * 2 * np.pi / 72, degree)
    coef = np.linalg.lstsq(design, source, rcond=None)[0]
    leverage = np.sum(design * np.linalg.pinv(design).T, axis=1)
    loo = (source - design @ coef) / (1 - leverage[:, None])
    variance = max(float(np.square(loo).mean()), (1 / 255) ** 2)
    return {
        "coef": coef,
        "phi": features(np.arange(720) * 2 * np.pi / 720, degree),
        "variance": np.array(variance),
    }


def average_feature_covariance(coef, phi, pilot, variance, seed):
    """Estimate the mean conditional covariance from 4,096 antithetic source draws."""
    rng = np.random.default_rng(seed)
    counts = np.bincount(
        ((np.arange(2048) + 0.5) * 720 / 2048).astype(int), minlength=720
    )
    z = []
    weights = []
    for j, count in enumerate(counts):
        noise = rng.normal(size=(count, 16))
        noise = np.r_[noise, -noise]
        z.append((phi[j] @ coef[:, pilot])[None] + np.sqrt(variance) * noise)
        weights.extend([1 / (720 * 2 * count)] * (2 * count))
    z = np.concatenate(z)
    weights = np.array(weights)
    assert len(z) == 4096 and np.isclose(weights.sum(), 1)
    psum = np.zeros(720)
    second = np.zeros((phi.shape[1], phi.shape[1]))
    for start in range(0, len(z), 512):
        p, mean = posterior(z[start : start + 512], coef, phi, pilot, variance)
        w = weights[start : start + 512]
        psum += w @ p
        second += (mean.T * w) @ mean
    result = (phi.T * psum) @ phi - second
    result = (result + result.T) / 2
    assert np.linalg.eigvalsh(result).min() > -1e-10
    return result


def compare(model, views, obj, mask_id):
    """Use identical pilot means and rank for both maps. Only the covariance differs."""
    pilot, main, target = MASKS[mask_id]
    coef, phi, variance = model["coef"], model["phi"], float(model["variance"])
    average = average_feature_covariance(
        coef, phi, pilot, variance, 20261023 + obj * 100 + mask_id
    )
    q, fixed_map = reduced_readout(average, coef, main, target, variance, 2)
    means, covs = conditional_moments(views[:, pilot], coef, phi, pilot, variance)
    offset = means @ coef[:, target]
    residual = views[:, main] - means @ coef[:, main]
    fixed = offset + residual @ fixed_map.T @ q.T
    maps = np.stack(
        [reduced_readout(cov, coef, main, target, variance, 2)[1] for cov in covs]
    )
    configured = offset + np.einsum("npd,nd->np", maps, residual) @ q.T
    return np.stack(
        [
            np.square(pred - views[:, target]).mean(axis=1)
            for pred in (configured, fixed)
        ]
    )


def run(path, output, subset=None):
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest not in ARCHIVES:
        raise ValueError(
            "Unexpected archive SHA-256. Use an unmodified COIL ZIP listed in the README."
        )
    size = ARCHIVES[digest]
    ids = subset or list(range(1, size + 1))
    if len(ids) != len(set(ids)) or min(ids) < 1 or max(ids) > size:
        raise ValueError(f"Choose distinct object IDs from 1 to {size}.")
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Use a new output directory: {output}")
    output.mkdir(parents=True, exist_ok=True)
    rows = []
    with ZipFile(path) as archive:
        for obj in ids:
            model = fit_fourier(images(archive, size, obj, SOURCE))
            test = images(archive, size, obj, TEST)
            scores = np.stack([compare(model, test, obj, i) for i in range(len(MASKS))])
            configured, fixed = scores.mean(axis=(0, 2))
            rows.append(
                {"object": obj, "configured": float(configured), "fixed": float(fixed)}
            )
            print(
                f"COIL-{size} object {obj:3d}   configured {configured:.7f}   fixed {fixed:.7f}",
                flush=True,
            )
    (output / "objects.json").write_text(
        json.dumps(rows, indent=2, allow_nan=False) + "\n"
    )
    values = np.array([[row["configured"], row["fixed"]] for row in rows])
    gains = 1 - values[:, 0] / values[:, 1]
    rng = np.random.default_rng(20261026 if size == 20 else 20261042)
    indices = rng.integers(len(ids), size=(10000, len(ids)))
    result = {
        "collection": f"COIL-{size}",
        "objects": len(ids),
        "configured": float(values[:, 0].mean()),
        "fixed": float(values[:, 1].mean()),
        "gain_percent": float(100 * gains.mean()),
        "ci95_percent": (
            100 * np.quantile(gains[indices].mean(axis=1), [0.025, 0.975])
        ).tolist(),
        "wins": int((gains > 0).sum()),
        "archive_sha256": digest,
    }
    (output / "summary.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    print(result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--objects",
        nargs="+",
        type=int,
        help="Optional subset for quick checks, e.g. --objects 1 2",
    )
    args = parser.parse_args()
    run(args.archive, args.output, args.objects)
