"""Check the unit-circle limit using simulated pilots and exact main-block risk."""

import argparse
import math

import numpy as np

from .geometry import circle_readout, critical_risk


def simulate(n, k, trials, seed):
    if trials < 2 or not 0 < k < n:
        raise ValueError("Use at least two trials and 0 < k < n.")
    rng = np.random.default_rng(seed)
    # Rotational symmetry makes the risk independent of the true angle.
    truth = np.array([1.0, 0.0])
    pilots = truth + rng.standard_normal((trials, 2)) / math.sqrt(k)
    matrix, bias = circle_readout(pilots, k=k, n=n)
    error = matrix @ truth + bias - truth
    # Integrate out Z₁ instead of sampling its noise.
    risk = n * ((error**2).sum(axis=1) + (matrix**2).sum(axis=(1, 2)) / (n - k))
    return risk.mean(), risk.std(ddof=1) / math.sqrt(trials)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=16384)
    parser.add_argument("--k", type=int, default=128)
    parser.add_argument("--trials", type=int, default=50000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    try:
        mean, se = simulate(**vars(args))
    except ValueError as exc:
        parser.error(str(exc))
    c = args.k / math.sqrt(args.n)
    print(f"Unit circle   n={args.n}   k={args.k}   k/√n={c:.3f}")
    print(f"Curvature shrinkage, finite n     {mean:.5f}  (SE {se:.5f})")
    print(f"Minimax limit at this ratio       {critical_risk(c):.5f}")


if __name__ == "__main__":
    main()
