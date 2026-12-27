import unittest

import numpy as np
from PIL import Image

import bare
from nx_control import Trial, classify, plan, shaped, signature
from nx_stats import OUT, SEEDS, compare, rows


class Transfer(unittest.TestCase):
    def test_geometric_units(self):
        for shape in ("hex", "mild", "oval", "polygon"):
            e = shaped(25, shape)
            self.assertAlmostEqual(max(e.m.geom("wall").size), 0.0125)
            self.assertEqual(e.m.neq, 0)

    def test_estimation(self):
        for j in range(5):
            self.assertEqual(classify(signature(j)), j)
        self.assertEqual(sum(a["k"] == a["case"][1] for a in rows("final_fb")), 350)
        self.assertEqual(
            sum(a["k"] == 2 and a["case"][1] == 3 for a in rows("base_fb")), 40
        )

    def test_delay(self):
        t = Trial()
        x = t.reset(25, 0, 2811000, 100, "cal", "match")
        t.e.x[251:300, :] = np.nan
        np.testing.assert_array_equal(t.observe(), x)

    def test_holdout(self):
        for j in range(5):
            a, b = [np.array(plan(d, j, "robust")) for d in [26, 28]]
            np.testing.assert_allclose(plan(25, j, "unseen"), a - 0.5 * (b - a))

    def test_arms(self):
        s = rows("results")
        for k, v in s["paired"].items():
            self.assertEqual(compare(v["arms"], v["control"]), v, k)
        for seed in SEEDS:
            a = rows("log_" + str(seed))
            self.assertEqual(a["steps"], 4096)
            self.assertEqual({x[0] for x in a["episodes"]}, {26, 28, 30})
        for r in rows("bullet"):
            self.assertEqual(
                next(a for a in rows("ppo_11") if a["case"][:3] == r["case"][:3])["ok"],
                r["ok"],
            )
            self.assertFalse(any(z["necessary"] for z in r["bullet"]))

    def test_replay(self):
        with Image.open(OUT.parent.parent / "gifs/contact_delay.gif") as f:
            self.assertEqual(f.n_frames, 204)
            for i in range(f.n_frames):
                f.seek(i)
                f.load()
        for d in [25, 27, 29, 31]:
            with np.load(OUT / f"panel_{d}.npz") as z:
                r = bare.score(z["x"])
            target = next(a for a in rows("lock_11") if a["case"][0] == d)
            for k, v in r.items():
                np.testing.assert_allclose(v, target[k], atol=1e-7)
            self.assertTrue(r["ok"])
