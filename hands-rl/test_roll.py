import unittest

import mujoco as mj
import numpy as np
from PIL import Image

import bare
from roll import OUT, SHIFT, Engine
from roll_audit import audit, read
from roll_diag import play
from roll_portable import policy


class LowRoll(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.e = Engine()
        with np.load(OUT / "ppo_11_blind.npz") as f:
            cls.x = f["x"]
            cls.actions = f["actions"]

    def test_geometry(self):
        m, t = self.e.m, self.e.t
        old, t0, _ = bare.plant()
        np.testing.assert_array_equal(m.mesh_vert, old.mesh_vert)
        np.testing.assert_allclose(m.body("stage").pos, old.body("stage").pos + SHIFT)
        self.assertEqual(t, t0)
        self.assertEqual(m.ngeom, old.ngeom)
        self.assertEqual(m.opt.disableflags, old.opt.disableflags)
        self.assertEqual(m.body("right_R-Carpals_8d1f1041").weldid[0], 0)
        self.assertEqual(m.jnt_type[-1], mj.mjtJoint.mjJNT_FREE)
        self.assertEqual(m.neq, 0)
        for g in t + [m.geom("wall").id, m.geom("stand").id]:
            np.testing.assert_array_equal(m.geom_friction[g], [1.2, 0.0002, 0.002])

    def test_replay(self):
        result = play(self.e, 330000, self.actions)
        self.assertTrue(result["ok"], result)
        self.assertFalse(self.e.d.xfrc_applied.any() or self.e.d.qfrc_applied.any())
        self.assertEqual(bare.score(self.x)["swaps"], [20, 20, 20])
        self.assertFalse(self.x[98:, 35:38].any())
        np.testing.assert_allclose(bare.score(self.x)["spin"], 363.426534, atol=0.001)

    def test_false_positives(self):
        for col, val in [
            (36, 1),
            (37, 1),
            (23, 0.004),
            (26, 0.11),
            (slice(29, 31), 0),
            (41, 359),
        ]:
            x = self.x.copy()
            x[-8, col] = val
            self.assertFalse(bare.score(x)["ok"])

    def test_controller_and_policy(self):
        for seed in (11, 22, 33):
            predict = policy(seed)
            a = predict(np.zeros(10, np.float32))
            self.assertTrue(np.all(np.abs(a) <= 1))
        self.assertEqual(read("legacy")[0]["sample"], 190027)

    def test_publication(self):
        with Image.open(bare.HERE.parent / "gifs/roll2_ppo_11_blind.gif") as im:
            self.assertEqual(im.n_frames, 204)
            for i in range(im.n_frames):
                im.seek(i)
                im.load()
        for p in bare.HERE.parent.glob("README*.md"):
            s = p.read_text(encoding="utf8")
            for ref in (
                "report.pdf",
                "README.md",
                "comparison.png",
                "ppo_11_blind.npz",
            ):
                self.assertEqual(s.count("hands-rl/roll2/" + ref), 1)
                self.assertTrue((OUT / ref).exists())

    def test_archives(self):
        self.assertEqual(audit(), read("summary"))


if __name__ == "__main__":
    unittest.main()
