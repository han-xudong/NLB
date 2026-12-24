import json
import re
import unittest
from pathlib import Path

import numpy as np

from scripts.curvature import METHODS, MODELS, risks

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"


def chart_data(name):
    # The chart constants are JSON literals inside a classic, offline script.
    script = (DOCS / "measurements.js").read_text(encoding="utf-8")
    literal = script.split(f"const {name} = ", 1)[1].split(";", 1)[0]
    return json.loads(literal)


class ProjectPageTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.page = (DOCS / "index.html").read_text(encoding="utf-8")
        cls.readme = (ROOT / "README.md").read_text(encoding="utf-8")

    def test_assets_are_inside_docs(self):
        assets = re.findall(
            r'<(?:script|img|link)\b[^>]*? (?:src|href)="([^"]+)"', self.page
        )
        self.assertLess(assets.index("measurements.js"), assets.index("main.js"))
        for asset in assets:
            with self.subTest(asset=asset):
                path = (DOCS / asset).resolve()
                self.assertTrue(path.is_relative_to(DOCS) and path.is_file())

    def test_gaussian_table(self):
        rows = np.array([risks(model) for model in MODELS]).T
        for name, row in zip(METHODS, rows):
            values = " | ".join(f"{value:.3f}" for value in row)
            self.assertIn(f"| {name} | {values} |", self.readme.replace("**", ""))

    def test_distribution_matches_tables(self):
        groups = chart_data("gains")
        seeds = {
            "COIL-20": 20261026,
            "COIL-100": 20261042,
            "CO3D": 1352026,
            "MVImgNet": 1382026,
        }
        self.assertEqual(len(groups), 6)
        self.assertEqual(sum(map(len, groups.values())), 208)
        for name, values in groups.items():
            with self.subTest(collection=name):
                data = np.array(values)
                n = len(data)
                label = name.replace("MVImgNet ", "MVImgNet RGB ")
                mean = f"{data.mean():.2f}%"
                wins = f"{(data > 0).sum()}/{n}"
                rng = np.random.default_rng(seeds[name.split()[0]])
                draws = rng.integers(0, n, (10000, n))
                low, high = np.quantile(data[draws].mean(axis=1), [0.025, 0.975])
                interval = f"{low:.2f}–{high:.2f}%"
                self.assertIn(
                    f"| {label} | {mean} ({interval}) | {wins} |", self.readme
                )
                row = next(
                    line for line in self.page.splitlines() if f">{label}</th>" in line
                )
                self.assertIn(f"{mean}</td>", row)
                self.assertIn(f"[{low:.2f}, {high:.2f}]", row)
                self.assertIn(f">{wins}</td>", row)

    def test_transition_points(self):
        series = chart_data("measured")
        self.assertEqual(set(series), {"circle", "torus"})
        for points in series.values():
            self.assertEqual([ratio for ratio, _, _ in points], [0.5, 1.0, 2.0])
            self.assertTrue(np.isfinite(points).all())
            for _, mean, se in points:
                self.assertGreater(mean, 0)
                self.assertGreater(se, 0)

    def test_citation_matches_page_and_readme(self):
        bib = (DOCS / "paper.bib").read_text(encoding="utf-8").strip()
        self.assertIn(bib, self.page)
        self.assertIn(bib, self.readme)


if __name__ == "__main__":
    unittest.main()
