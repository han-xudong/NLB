"""Reproduce the three readouts in the README's Gaussian risk table."""

import numpy as np

N, K, REPEATS = 16384, 128, 32
MODELS = ("circle", "curve", "torus")
METHODS = ("Tangent projection", "Corrected tangent", "Curvature shrinkage")


def unit(t):
    return np.stack((np.cos(t), np.sin(t)), axis=-1)


def dot(a, b):
    return (a * b).sum(axis=-1)


def curve(t):
    """Position and first two derivatives of the polar curve r = 1 + 0.3 cos(2t)."""
    u, v = unit(t), unit(t + np.pi / 2)
    r = 1 + 0.3 * np.cos(2 * t)[..., None]
    dr = -0.6 * np.sin(2 * t)[..., None]
    ddr = -1.2 * np.cos(2 * t)[..., None]
    return r * u, dr * u + r * v, (ddr - r) * u + 2 * dr * v


def project_curve(z):
    # Start at the nearest grid point, then minimize squared distance by Newton's method.
    grid = np.arange(1024) * (2 * np.pi / 1024)
    points = curve(grid)[0]
    delta = z[:, None, :] - points
    t = grid[dot(delta, delta).argmin(axis=1)]
    for _ in range(4):
        p, v, a = curve(t)
        t -= dot(p - z, v) / (dot(v, v) + dot(p - z, a))
    p, v, a = curve(t)
    speed2 = dot(v, v)
    normal = np.stack((v[:, 1], -v[:, 0]), axis=1) / np.sqrt(speed2[:, None])
    return p, normal, dot(a, normal) / speed2


def pilot_noise(model, locations, dimension):
    # Match the confirmation run's pilot stream and orthonormal cosine design.
    # The last two indices select n = 16384 and k / sqrt(n) = 1.
    rng = np.random.default_rng([9952026, 101, MODELS.index(model), 2, 1])
    noise = rng.standard_normal((K, locations, REPEATS))
    freq = np.arange(dimension)[:, None]
    basis = np.sqrt(2) * np.cos(np.pi * freq * (np.arange(K) + 0.5) / K)
    basis[0] = 1
    return np.einsum("dk,kij->ijd", basis / K, noise).reshape(-1, dimension)


def risks(model):
    """Mean conditional n × MSE for each readout at the paper's pilot budget."""
    angles = np.arange(16) * np.pi / 8
    if model == "curve":
        # Add the four inflection points to the uniform angle grid.
        t = np.arccos((1.8 - np.sqrt(1.8**2 + 4 * 0.27 * 1.72)) / 0.54) / 2
        truth = curve(np.r_[angles, t, np.pi - t, np.pi + t, 2 * np.pi - t])[0]
    elif model == "torus":
        axes = unit(angles[::4])
        truth = np.array([np.r_[a, 0.5 * b] for a in axes for b in axes])
    elif model == "circle":
        truth = unit(angles)
    else:
        raise ValueError(f"Unknown model: {model}")

    target = np.repeat(truth, REPEATS, axis=0)
    pilot = target + pilot_noise(model, *truth.shape)
    risk = np.zeros(3)
    # The torus consists of two independent planar factors. Risks add.
    radii = (1.0, 0.5) if model == "torus" else (1.0,)
    for factor, radius in enumerate(radii):
        start = 2 * factor
        z = pilot[:, start : start + 2]
        if model == "curve":
            p, normal, curvature = project_curve(z)
        else:
            normal = z / np.linalg.norm(z, axis=1, keepdims=True)
            p, curvature = radius * normal, -1 / radius

        # Integrate out the main block. Each tangent contributes variance 1/(n-k).
        r = N - K
        gap = dot(target[:, start : start + 2] - p, normal)
        corrected = gap - curvature / (2 * K)
        weight = r * curvature**2 / (2 * K**2 + r * curvature**2)
        risk[0] += N * np.mean(gap**2 + 1 / r)
        risk[1] += N * np.mean(corrected**2 + 1 / r)
        risk[2] += N * np.mean((1 - weight) ** 2 * corrected**2 + (1 + weight**2) / r)
    return risk


if __name__ == "__main__":
    print(f"{'Readout':24}  Circle   Curve   Torus")
    for name, row in zip(METHODS, np.array([risks(m) for m in MODELS]).T):
        print(f"{name:24}" + "".join(f"{value:8.3f}" for value in row))
