import unittest

import numpy as np

from five_audit import audit, get, valid


class Experiments(unittest.TestCase):
    def test_rebuild(self):
        original = get("summary")
        self.assertEqual(original, audit())
        for r in original.values():
            self.assertEqual(r["hits"] - r["base"], r["gain"] - r["loss"])
            self.assertEqual(sum(r["friction"]), r["hits"])
            self.assertEqual(sum(r["shape"]), r["hits"])

    def test_nonoverlap(self):
        seeds = set()
        for start in [32000000, 33000000, 35000000]:
            curr = {r["case"][2] for r in get(str(start) + "_0")}
            self.assertEqual(len(curr), 350)
            self.assertFalse(seeds & curr)
            seeds.update(curr)
        for v in get("development")["data"]:
            self.assertNotIn(v["src"]["case"][2], seeds)
            self.assertTrue(all(valid(r) == r["ok"] for r in v["results"].values()))

    def test_strict(self):
        r = next(r for r in get("32000000_4") if r["ok"])
        for field, v in [
            ("low_mm", 2),
            ("min_pairs", 1),
            ("spin", 359.999),
            ("spin", 370.001),
            ("speed", 0.1),
            ("slip", 0.003),
            ("peak", 6),
            ("steps", 4059),
            ("progress", 0),
        ]:
            self.assertFalse(valid({**r, field: v}))

    def test_replay(self):
        from five import Candidate

        for k in ["0", "1", "2", "3", "4", "1234"]:
            case = get("32000000_" + k)[0]["case"]
            first = Candidate(k).run(case)
            self.assertEqual(first["steps"], 4060)
            self.assertTrue(np.isfinite(first["spin"]))
        self.assertAlmostEqual(
            Candidate("0").run(case)["spin"], Candidate("0").run(case)["spin"], places=9
        )

    def test_calibration(self):
        dev = get("development")
        choices = []
        for j in range(5):
            rows = [r for r in dev["data"] if r["src"]["case"][1] == j]

            def value(k, rows=rows):
                z = 0
                for v in rows:
                    r, s = v["results"][str(k)], v["src"]
                    z += (
                        2 * r["ok"]
                        + r["clear"]
                        + 0.4 * (r["min_pairs"] >= 2)
                        - min(1, abs(r["spin"] - s["spin"]) / 90)
                        - min(1, abs(r["low_mm"] - s["low_mm"]) / 5)
                        - min(0.5, abs(r["peak"] - s["peak"]) / 8)
                    )
                return z

            choices.append(max(range(6), key=value))
        self.assertEqual(choices, dev["choices"])
