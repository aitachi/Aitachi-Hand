import unittest

import numpy as np

from gx import SEEDS, TEST, TRAIN, PolicyTrial, actor
from gx_order import order_for
from gx_stats import ALG, get, hexes, panels, rig
from nx_control import fillet


class General(unittest.TestCase):
    def test_support(self):
        for s in TRAIN + TEST:
            if not s.startswith("fillet"):
                continue
            points = fillet(int(s[6:]) / 100)
            self.assertAlmostEqual(np.linalg.norm(points, axis=1).max(), 1)
            t = PolicyTrial("4")
            t.shape = s
            t.radius = 0.015
            a = np.linspace(-5, 5, 481)
            exact = (np.c_[np.cos(a), np.sin(a)] @ points.T).max(1)
            np.testing.assert_allclose(1 + t.offset(a) / t.radius, exact, atol=1e-10)

    def test_actors(self):
        for alg in ALG[1:]:
            for s in SEEDS:
                name = f"{alg}_{s}"
                action = actor(name)(np.ones(16))
                self.assertEqual(action.shape, (3,))
                self.assertTrue(np.all(abs(action) <= 1))

    def test_order(self):
        t = np.tile(np.arange(3) * np.pi * 2 / 3, (180, 1))
        for cone in [False, True]:
            v = order_for(t, 0.2, 1.2, cone)
            self.assertEqual(sorted(v[1]), [0, 1, 2])
            self.assertTrue(0 <= v[3] <= 60)
            self.assertAlmostEqual(v[0], order_for(t, 0.2 + np.pi / 3, 1.2, cone)[0])

    def test_results(self):
        summary = get("summary")
        self.assertEqual(panels(), summary["main"])
        self.assertEqual(hexes(), summary["hex"])
        self.assertEqual(rig(), summary["rig"])
        for alg in ALG:
            v = summary["main"][alg]
            self.assertEqual(v["wins"] - v["losses"], v["hits"][1] - v["hits"][0])
            self.assertEqual(sum(c[-1] for c in v["shape"]), v["n"])
        self.assertLess(max(get("rig")["fk"]), 1e-5)
