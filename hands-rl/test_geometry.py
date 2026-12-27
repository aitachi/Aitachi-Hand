import unittest

import numpy as np
from PIL import Image

import bare
from cg_core import OUT, SEEDS, TEST, TRAIN, Engine, actor, shortlist, space
from cg_monitor import Halt, Monitor
from cg_refine import choose
from cg_stats import collect, read


class GeometryStudy(unittest.TestCase):
    def test_trials(self):
        before = read("summary")
        collect()
        self.assertEqual(before, read("summary"))
        self.assertEqual(before["total"], 17745)
        self.assertEqual(read("paired")["allocation"]["win"], 310)
        for key, pair in read("paired").items():
            self.assertAlmostEqual(
                read("intervals")[key][0],
                100 * (pair["win"] - pair["loss"]) / pair["n"],
            )
        for seed in SEEDS:
            self.assertEqual(
                read(f"peer_test_joint_{seed}"), read(f"linux_test_joint_{seed}")
            )

    def test_policy(self):
        for variant, seeds in [
            ("joint", SEEDS),
            ("sequential", SEEDS[:5]),
            ("raw", SEEDS[:5]),
            ("reward", SEEDS[:5]),
        ]:
            for s in seeds:
                meta = read(f"{variant}_{s}")
                self.assertTrue(all(r[0] in TRAIN for r in meta["episodes"]))
                self.assertTrue(
                    all(
                        r["case"][0] in TRAIN
                        for block in meta["ranking"]
                        for r in block["rows"]
                    )
                )
                self.assertEqual(
                    meta["pose"],
                    14
                    if variant == "sequential"
                    else max(meta["ranking"], key=lambda x: x["value"])["p"],
                )
                self.assertEqual(
                    actor(OUT / f"{variant}_{s}.npz")(np.zeros(16, np.float32)).shape,
                    (3,),
                )

    def test_mechanics(self):
        self.assertEqual(shortlist(), [14, 15, 9, 1])
        self.assertEqual(sum(t["eligible"] for t in space()), 14)
        m = read("mechanics")
        self.assertEqual(len(m), 312)
        self.assertEqual(sum(t["support"] for t in m), 154)
        self.assertEqual(sum(t["passed"] for t in m), 46)
        self.assertTrue(all(t["margin"] > 0 for t in m))

    def test_monitor(self):
        rows = read("monitor")
        self.assertEqual(
            [t["ok"] for t in rows], [t["ok"] for t in read("extra_confirm_track_11")]
        )
        w = Monitor()
        x = np.zeros(43)
        x[36] = 1
        w(1, x)
        x[36] = 0
        with self.assertRaises(Halt):
            w(2, x)

    def test_trace(self):
        for d in TRAIN + TEST:
            for prefix in ["panel", "trace"] if d in TEST else ["trace"]:
                with np.load(OUT / f"{prefix}_{d}.npz") as f:
                    result = bare.score(f["x"])
                key = (
                    "extra_test_retrieve_11"
                    if prefix == "panel"
                    else "linux_test_joint_11"
                )
                row = next(r for r in read(key) if r["case"][0] == d)
                for k, v in result.items():
                    np.testing.assert_allclose(v, row[k], atol=1.0e-7)
                if prefix == "panel":
                    self.assertTrue(result["ok"])
        with Image.open(bare.HERE.parent / "gifs/geometry_transfer.gif") as im:
            self.assertEqual(im.n_frames, 204)
            for i in range(im.n_frames):
                im.seek(i)
                im.load()
                self.assertEqual(im.size, (816, 666))

    def test_local_physics(self):
        e = Engine(27, choose(27, 0))
        e.configure(e.pose, 1.2, 0.002)
        self.assertAlmostEqual(e.m.geom("wall").size[0], 0.0135)
        self.assertAlmostEqual(e.m.body("lid").mass[0], 0.0032)
        self.assertEqual(e.m.neq, 0)
        self.assertEqual(e.m.body("right_R-Carpals_8d1f1041").weldid[0], 0)
        e.reset(612700, jitter=0.00065, error=0.00018)
        with np.load(OUT / "panel_27.npz") as f:
            for a in f["actions"]:
                if e.step(a)[2]:
                    break
        self.assertGreater(e.result["spin"], 350)
        self.assertFalse(e.d.xfrc_applied.any() or e.d.qfrc_applied.any())


if __name__ == "__main__":
    unittest.main()
