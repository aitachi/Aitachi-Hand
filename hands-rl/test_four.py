import unittest
import json
import numpy as np
from four import ROOT, make, movement, run


class FourTests(unittest.TestCase):
    def test_control(self):
        e = make()
        self.assertEqual(len(e.tips), 4)
        m = e.core.model
        np.testing.assert_allclose(m.geom_friction[e.ids, 0], 1.25)
        np.testing.assert_allclose(m.geom_friction[list(e.palm) + [e.coin], 0], 1.20)
        x = np.array(json.loads((ROOT / "four_policy.json").read_text()))
        self.assertTrue((np.ptp(movement(x), axis=0) > 0).all())
        r = run(e, x, 41001, 300)
        self.assertFalse(
            e.core.data.xfrc_applied.any() or e.core.data.qfrc_applied.any()
        )
        self.assertGreater(min(r["hit"]), 0)

    def test_counts(self):
        rows = json.loads((ROOT / "four_eval.json").read_text())
        self.assertEqual([r["seed"] for r in rows], list(range(41000, 41100)))
        good = [r for r in rows if r["success"]]
        for r in good:
            self.assertTrue(r["deg"] >= 360 and r["still"] >= 5 and r["peak"] <= 2)
            self.assertTrue(
                min(r["cycles"]) >= 3
                and min(r["push"]) >= 5
                and min(r["work_proxy_uJ"]) >= 1
            )
        short = [r for r in good if r["steps"] <= 150]
        self.assertEqual(
            (len(good), len(short), sum(r["air"] == 0 for r in short)), (51, 48, 43)
        )

    def test_trace(self):
        log = json.loads((ROOT / "four_trace.json").read_text())
        self.assertEqual(len(log), 142)
        counts = np.zeros(4, int)
        for t, row in enumerate(log, 1):
            self.assertEqual(row["frame"], t)
            counts += (
                np.array(row["contact"])
                & (np.array(row["torque_Nm"]) > 1e-6)
                & (row["delta"] > 1e-4)
            )
            self.assertEqual(counts.tolist(), row["push"])
        self.assertEqual(counts.tolist(), [23, 46, 25, 42])
        self.assertEqual(log[-1]["stable"], 5)
