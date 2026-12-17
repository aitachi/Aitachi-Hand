import unittest

import mujoco as mj
import numpy as np
from PIL import Image

from air_audit import audit
from air_turn import HERE, OUT, Engine, score


class TestAir(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with np.load(OUT / "ppo_11.npz") as f:
            cls.x = f["x"]
            cls.actions = f["actions"]

    def test_physics(self):
        e = Engine()
        self.assertEqual(e.m.body("right_R-Carpals_8d1f1041").weldid[0], 0)
        self.assertEqual(e.m.jnt_type[-1], mj.mjtJoint.mjJNT_FREE)
        self.assertEqual(e.m.neq, 0)
        self.assertTrue((e.m.actuator_trnid[:, 0] < 16).all())
        e.reset(170000)
        for a in self.actions:
            e.step(a)
        self.assertTrue(e.result["ok"], e.result)
        self.assertFalse(e.d.xfrc_applied.any() or e.d.qfrc_applied.any())
        self.assertAlmostEqual(e.result["spin"], score(self.x)["spin"], delta=0.5)

    def test_no_table(self):
        x = self.x
        launch = np.flatnonzero(np.diff((x[:, 36] > 0).astype(int)) == -1)[0] + 1
        self.assertEqual(launch, 93)
        self.assertFalse(x[launch:, 35:38].any())
        self.assertGreaterEqual((x[launch:, 29:32] > 0.001).sum(1).min(), 2)
        # The old repeated lift-and-replace clip cannot pass this test.
        old = np.load(HERE / "finger_turn/lift.npz")["support"] > 0.001
        self.assertGreater(np.count_nonzero(np.diff(old.astype(int)) == 1), 1)

    def test_angle_and_settle(self):
        x = self.x
        w, i, j, k = x[:, 19:23].T
        yaw = np.degrees(
            np.unwrap(np.arctan2(2 * (w * k + i * j), 1 - 2 * (j * j + k * k)))
        )
        np.testing.assert_allclose(yaw - yaw[299], x[:, 41] - x[299, 41], atol=1e-7)
        self.assertGreater(yaw[-1] - yaw[299], 360)
        self.assertGreater((yaw[350:3180] - yaw[300:3130]).min(), 0)
        self.assertTrue(score(x)["ok"])

    def test_reject_shortcuts(self):
        for row, columns, value in [
            (2020, 36, 1),
            (100, 37, 1),
            (1500, slice(29, 32), 0),
            (-1, 26, 0.2),
            (-2, 23, 0.006),
            (slice(None), 38, 0),
            (slice(None), 32, 0),
            (slice(None), 41, 0),
        ]:
            changed = self.x.copy()
            changed[row, columns] = value
            self.assertFalse(score(changed)["ok"], (row, columns))

    def test_archive(self):
        audit()
        with Image.open(HERE.parent / "gifs/air_ppo_11.gif") as im:
            self.assertEqual(im.n_frames, 168)
            for k in range(im.n_frames):
                im.seek(k)
                im.load()
                self.assertEqual(im.size, (904, 500))


if __name__ == "__main__":
    unittest.main()
