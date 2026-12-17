"""Run from hands-rl with python -m unittest test_finger_turn."""

import json
import unittest

import numpy as np
from PIL import Image

from finger_turn import HERE, OUT, build, cycle, floating, mj, run, score, track


class FingerTurn(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.free = build(True)
        cls.fixed = build(False)

    def test_isolation(self):
        for m, t, a in (self.free, self.fixed):
            self.assertEqual(m.neq, 0)
            self.assertEqual(m.njnt, 17)
            self.assertEqual(m.body("right_R-Carpals_8d1f1041").weldid[0], 0)
            self.assertTrue(all(m.actuator_trnid[:, 0] < 16))
            self.assertTrue(
                all(m.body(n).jntnum[0] == 0 for n in ("stage", "down", "right_mount"))
            )
            np.testing.assert_allclose(m.geom_friction[t, 0], 1.2)
        self.assertEqual(self.free[0].jnt_type[-1], mj.mjtJoint.mjJNT_FREE)
        self.assertEqual(self.fixed[0].jnt_type[-1], mj.mjtJoint.mjJNT_HINGE)

    def test_rollouts(self):
        for free, b, name in [(True, self.free, "lift"), (False, self.fixed, "neck")]:
            path = floating(*b[:2]) if free else track(cycle(*b[:2]))
            fresh = run(b, free, path)
            result = score(fresh, free)[0]
            self.assertTrue(result["ok"], result)
            with np.load(OUT / (name + ".npz")) as saved:
                self.assertTrue(score(saved, free)[0]["ok"])
                for field in fresh:
                    np.testing.assert_allclose(fresh[field], saved[field], atol=1e-7)
            self.assertGreater(np.ptp(fresh["q"][:, :10], axis=0).min(), 0.01)
            with Image.open(HERE.parent / "gifs" / ("finger_" + name + ".gif")) as im:
                self.assertEqual(
                    im.n_frames, len(range(0, len(path) * (8 if free else 15), 20)) + 1
                )
                for k in range(im.n_frames):
                    im.seek(k)
                    im.load()
                    self.assertEqual(im.size, (904, 494))

    def test_missing_digit(self):
        for name, columns in [
            ("thumb", slice(0, 4)),
            ("index", slice(4, 7)),
            ("middle", slice(7, 10)),
        ]:
            path = floating(*self.free[:2])
            path[:, columns] = path[0, columns]
            r = score(run(self.free, True, path), True)[0]
            print(name, round(r["angle_deg"], 2), round(r["peak_mm"], 2), r["ok"])
            self.assertFalse(r["ok"])

    def test_reject_motion_without_drive(self):
        for free, name in [(True, "lift"), (False, "neck")]:
            for digit in range(3):
                with np.load(OUT / (name + ".npz")) as f:
                    trace = dict(f)
                trace["torque"][:, digit] = 0
                self.assertFalse(score(trace, free)[0]["ok"])
            data = json.loads((OUT / (name + ".json")).read_text())
            self.assertEqual(len(data["trials"]), 100)
            self.assertEqual(data["passed"], sum(r["ok"] for r in data["trials"]))
            self.assertLess(abs(data["frozen"]["angle_deg"]), 1)


if __name__ == "__main__":
    unittest.main()
