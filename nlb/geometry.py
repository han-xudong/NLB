"""Small, vectorized examples of the paper's critical-risk theorem."""

from operator import index

import numpy as np


def critical_risk(c, model="circle"):
    """Limit of n times minimax risk along k / sqrt(n) -> c > 0.

    The product torus is S¹(1) × S¹(1/2) in R⁴. Both examples have
    constant normal spectrum, so the supremum over locations drops out.
    """
    c = np.asarray(c, dtype=float)
    if not np.all(np.isfinite(c) & (c > 0)):
        raise ValueError("The budget ratio must be positive and finite.")
    spectra = {"circle": (0.5,), "torus": (0.5, 2.0)}
    if model not in spectra:
        raise ValueError("Use 'circle' or 'torus'.")
    normal = spectra[model]
    dimension = len(normal)  # One tangent per circle factor in these examples.
    return dimension + sum(lam / (c**2 + lam) for lam in normal)


def circle_readout(pilot, *, k, n):
    """Return (A, b) for the unit circle, before observing the main block.

    pilot is the sufficient statistic Z₀, of shape (..., 2), with noise
    covariance I/k. Apply A to Z₁ (noise covariance I/(n-k)) and add b.
    Supports one pilot or a batch of independent pilots.
    """
    k, n = index(k), index(n)
    if not 0 < k < n:
        raise ValueError("Require 0 < k < n.")
    z = np.asarray(pilot, dtype=float)
    if z.shape[-1:] != (2,) or not np.isfinite(z).all():
        raise ValueError("Expected finite pilot vectors of length two.")
    norm = np.linalg.norm(z, axis=-1, keepdims=True)
    # The nearest point is nonunique at the origin. Fix one deterministically.
    p = np.divide(z, norm, out=np.zeros_like(z), where=norm > 0)
    p = np.where(norm == 0, [1.0, 0.0], p)
    normal = p[..., :, None] * p[..., None, :]
    weight = (n - k) / (2 * k**2 + n - k)
    center = (1 - 1 / (2 * k)) * p  # H_p = -p on the unit circle.
    matrix = np.eye(2) - (1 - weight) * normal
    intercept = (1 - weight) * center
    return matrix, intercept
