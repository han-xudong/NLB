import unittest

import numpy as np

from nlb import circle_readout, critical_risk
from nlb.__main__ import simulate


class GeometryTests(unittest.TestCase):
    def test_critical_constants(self):
        c = np.array([0.5, 1, 2])
        np.testing.assert_allclose(critical_risk(c), [5 / 3, 4 / 3, 10 / 9])
        np.testing.assert_allclose(critical_risk(c, "torus"), [32 / 9, 3, 22 / 9])

    def test_projection_and_center(self):
        k, n = 128, 16384
        A, b = circle_readout([1.03, 0], k=k, n=n)
        weight = (n - k) / (2 * k**2 + n - k)
        np.testing.assert_allclose(A, np.diag([weight, 1]))
        np.testing.assert_allclose(b, [(1 - weight) * (1 - 1 / (2 * k)), 0])

    def test_freezing_the_pilot_preserves_affinity(self):
        rng = np.random.default_rng(3)
        A, b = circle_readout(rng.normal(size=(20, 2)), k=8, n=64)
        x, y = rng.standard_normal((2, 2))

        def predict(z):
            return A @ z + b

        np.testing.assert_allclose(
            predict(0.7 * x + 0.3 * y), 0.7 * predict(x) + 0.3 * predict(y)
        )

    def test_rotation_equivariance(self):
        z = np.array([0.6, 0.9])
        Q = np.array([[0.8, -0.6], [0.6, 0.8]])
        A, b = circle_readout(z, k=8, n=64)
        B, d = circle_readout(Q @ z, k=8, n=64)
        np.testing.assert_allclose(B, Q @ A @ Q.T)
        np.testing.assert_allclose(d, Q @ b)

    def test_circle_simulation_near_limit(self):
        mean, se = simulate(2**24, 4096, 50000, 7)
        self.assertLess(abs(mean - 4 / 3), 5 * se + 0.002)

    def test_invalid_inputs(self):
        for c in [0, -1, np.inf, np.nan]:
            with self.assertRaises(ValueError):
                critical_risk(c)
        with self.assertRaises(ValueError):
            critical_risk(1, "unknown")
        for value in [[1], [1, 2, 3], [1, np.inf]]:
            with self.assertRaises(ValueError):
                circle_readout(value, k=1, n=4)
        with self.assertRaises(ValueError):
            circle_readout([1, 0], k=4, n=4)
        for value, expected in zip(
            circle_readout([0, 0], k=2, n=4), circle_readout([1, 0], k=2, n=4)
        ):
            np.testing.assert_allclose(value, expected)


if __name__ == "__main__":
    unittest.main()
