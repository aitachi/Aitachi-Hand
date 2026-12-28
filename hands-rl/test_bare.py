import unittest

import mujoco as mj
import numpy as np
from PIL import Image

from bare import HERE, OUT, Engine, score
from bare_audit import audit
from finger_turn import build


class BareTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with np.load(OUT / "ppo_11_new.npz") as f:
            cls.x = f["x"]
            cls.actions = f["actions"]

    def test_mesh_identity(self):
        source, t, _a = build(True)
        e = Engine()
        self.assertEqual(source.ngeom - 23, e.m.ngeom)
        self.assertEqual(source.nbody, e.m.nbody)
        self.assertEqual(e.m.neq, 0)
        self.assertEqual(e.m.body("right_R-Carpals_8d1f1041").weldid[0], 0)
        self.assertTrue((e.m.actuator_trnid[:, 0] < 16).all())
        self.assertEqual(e.m.jnt_type[-1], mj.mjtJoint.mjJNT_FREE)
        for old, new in zip(t, e.t):
            self.assertEqual(e.m.geom_type[new], mj.mjtGeom.mjGEOM_MESH)
            self.assertEqual(source.geom_dataid[old], e.m.geom_dataid[new])
            np.testing.assert_array_equal(e.m.geom_pos[new], source.geom_pos[old])
            np.testing.assert_array_equal(e.m.geom_quat[new], source.geom_quat[old])
        np.testing.assert_array_equal(e.m.mesh_vert, source.mesh_vert)
        self.assertFalse(any("pad" in e.m.geom(i).name for i in range(e.m.ngeom)))

    def test_replay(self):
        e = Engine()
        e.reset(220000, error=0.00018)
        for action in self.actions:
            _, _, done = e.step(action)
            if done:
                break
        self.assertTrue(e.result["ok"], e.result)
        self.assertFalse(e.d.xfrc_applied.any() or e.d.qfrc_applied.any())
        self.assertLess(abs(e.result["spin"] - score(self.x)["spin"]), 4.0)

    def test_no_support(self):
        x = self.x
        off = np.flatnonzero(np.diff((x[:, 36] > 0).astype(int)) == -1)
        self.assertEqual(off.tolist(), [96])
        self.assertFalse(x[97:, 35:38].any())
        self.assertGreater(np.min(np.sort(x[97:, 29:32])[:, 1]), 0.001)
        self.assertGreater(np.ptp(x[:, :10], axis=0).min(), 0.01)
        self.assertEqual(score(x)["swaps"], [20, 20, 20])

    def test_continuity(self):
        w, i, j, k = self.x[:, 19:23].T
        yaw = np.degrees(
            np.unwrap(np.arctan2(2 * (w * k + i * j), 1 - 2 * (j * j + k * k)))
        )
        np.testing.assert_allclose(
            yaw - yaw[299], self.x[:, 41] - self.x[299, 41], atol=1e-6
        )
        self.assertGreater((yaw[350:3900] - yaw[300:3850]).min(), 4)
        self.assertTrue(score(self.x)["ok"])

    def test_reject(self):
        for row, col, value in [
            (150, 36, 1),
            (900, 37, 1),
            (400, slice(29, 32), 0),
            (-1, 26, 0.15),
            (-2, 23, 0.005),
            (slice(None), 38, 0),
            (slice(None), 33, 0),
            (slice(None), 41, 0),
        ]:
            x = self.x.copy()
            x[row, col] = value
            self.assertFalse(score(x)["ok"], (row, col))

    def test_gif(self):
        with Image.open(HERE.parent / "gifs/bare_ppo_11_new.gif") as im:
            self.assertEqual(im.n_frames, 204)
            for i in range(im.n_frames):
                im.seek(i)
                im.load()
                self.assertEqual(im.size, (904, 500))
        for path in HERE.parent.glob("README*.md"):
            self.assertEqual(
                path.read_text(encoding="utf8")
                .split("![")[1]
                .split("](")[1]
                .split(")")[0],
                "hands-rl/handoff/handoff.gif"
                if path.name in ("README.md", "README.zh.md")
                else "gifs/profile_oval.gif",
            )

    def test_metrics(self):
        audit()


if __name__ == "__main__":
    unittest.main()
