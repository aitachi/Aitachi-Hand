import unittest

import numpy as np
from PIL import Image

import bare
from cg_core import actor
from rx_control import OUT, coefficients
from rx_eval import cases
from rx_fit import target
from rx_stats import delta, load, mask, stats


class Profile(unittest.TestCase):
    def test_support(self):
        for shape in ["polygon", "mild", "oval", "hex"]:
            x = np.linspace(-np.pi, np.pi, 721)
            h, c = coefficients(shape)
            err = target(x, shape) - np.polynomial.chebyshev.chebval(np.cos(h * x), c)
            self.assertLess(np.sqrt(np.mean(err**2)) * 15.5, 0.015)

    def test_balance(self):
        rows = cases(range(25, 32))
        self.assertEqual(len({c[2] for c in rows}), 350)
        for tag in ("blind", "static", "passive", "full"):
            self.assertEqual(
                stats(mask("main_" + tag + "_0")), load("summary")["scores"][tag]
            )

    def test_train(self):
        for sub, n in [("", 2048), ("long/", 4096)]:
            for seed in [11, 22, 33]:
                t = load(f"{sub}log_{seed}")
                self.assertEqual(t["steps"], n)
                self.assertEqual({r[0] for r in t["episodes"]}, {26, 28, 30})
                self.assertFalse(
                    {r[2] for r in t["episodes"]} & {c[2] for c in cases(range(25, 32))}
                )
                a = actor(OUT / sub / f"pi_{seed}.npz")(np.zeros(16))
                self.assertTrue(np.all(np.abs(a) <= 1))

    def test_cross(self):
        for panel in ("track", "cross"):
            x = mask(panel + "_fb", "bullet")
            y = np.stack(
                [mask(panel + "_ppo", "bullet")]
                + [
                    mask(f"cross_{s}", "tracking" if panel == "track" else "bullet")
                    for s in (22, 33)
                ]
            )
            self.assertEqual(delta(y, x), load("summary")["contrasts"][panel + "_all"])
            self.assertEqual(stats(y), load("summary")["scores"][panel + "_all"])
        for f in [
            "track_fb",
            "track_ppo",
            "cross_fb",
            "cross_ppo",
            "cross_22",
            "cross_33",
        ]:
            for r in load(f):
                for k in ("bullet", "tracking"):
                    if k in r and r[k]["ok"]:
                        v = r[k]
                        self.assertTrue(
                            v["steps"] == 4060
                            and v["clear"]
                            and v["min_pairs"] >= 2
                            and min(v["swaps"]) >= 19
                            and v["speed"] < 0.1
                            and v["slip"] < 0.003
                            and 360 <= v["spin"] <= 370
                        )

    def test_delay_pairs(self):
        a, b = load("delay_full_0"), load("delay_full_11")
        self.assertEqual(len(a), 700)
        self.assertEqual([r["case"] for r in a], [r["case"] for r in b])
        self.assertEqual(len({r["case"][2] for r in a}), 175)
        for key, rows in [("0", a), ("11", b)]:
            self.assertEqual(
                [
                    sum(r["ok"] for r in rows if r["case"][3] == lag)
                    for lag in (0, 20, 60, 100)
                ],
                load("summary")["delay_passes_per_175"][key],
            )

    def test_panels(self):
        for d in [25, 26, 27, 31]:
            row = next(
                r
                for r in load("main_full_11")
                if r["case"][:2] == [d, 3] and r["case"][-1] == "oval" and r["ok"]
            )
            with np.load(OUT / f"panel_{d}.npz") as z:
                r = bare.score(z["x"])
            for name, v in r.items():
                np.testing.assert_allclose(v, row[name], atol=1e-7)
        with Image.open(OUT.parent.parent / "gifs/profile_oval.gif") as f:
            self.assertEqual(f.n_frames, 204)
            for i in range(f.n_frames):
                f.seek(i)
                f.load()
                self.assertEqual(f.size, (816, 666))
