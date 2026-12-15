import unittest
from cap import Cap, episode, np, mj, FLAT
from cap_audit import passes, read, ROOT, audit


class TestTripod(unittest.TestCase):
    def test_physics(self):
        env = Cap(2, trace=True)
        p = env.p
        self.assertEqual(p.m.joint("free_lid").type[0], mj.mjtJoint.mjJNT_FREE)
        self.assertNotIn(p.m.joint("free_lid").id, p.m.actuator_trnid[:, 0])
        self.assertEqual(p.m.neq, 0)
        self.assertEqual(len(set(p.tips)), 3)
        np.testing.assert_allclose(p.m.geom_friction[list(p.geoms) + p.tips, 0], 1.2)
        r = episode(env, 63000 if FLAT else 61000, lambda _: np.zeros(4))
        self.assertTrue(r["ok"], r)
        self.assertTrue(env.trace_rows[4]["stand"])
        self.assertEqual(len(env.trace_rows), 150)
        self.assertTrue(all(v["spin_deg"] == 0 for v in env.trace_rows[:76]))
        self.assertTrue(all(not v["stand"] for v in env.trace_rows[45:]))
        self.assertFalse(p.d.xfrc_applied.any() or p.d.qfrc_applied.any())

    def test_missing_finger(self):
        for finger in range(3):
            t = Cap(0)
            m = t.p.m
            geom = t.p.tips[finger]
            m.geom_contype[geom] = 0
            m.geom_conaffinity[geom] = 0
            r = episode(t, 0, lambda _: np.zeros(4))
            self.assertFalse(r["ok"])
            self.assertGreater(r["gaps"][finger], 0)

    def test_bad_traces(self):
        r = read(ROOT / "flat/demo.json")["result"]
        self.assertTrue(passes(r))
        for field, value in [
            ("turn", 359.99),
            ("stable_ms", 98),
            ("flip", False),
            ("height_mm", 40),
            ("tilt", 13),
            ("grasp", False),
            ("on_stand", False),
            ("gaps", [0, 1, 0]),
            ("low_N", [0, 1, 1]),
            ("bad", True),
            ("peak_mm", 2.01),
        ]:
            self.assertFalse(passes(dict(r, **{field: value})), field)

    def test_replay(self):
        for stand in ("post", "flat", "flat/tuned"):
            folder = ROOT / stand
            demo = read(folder / "demo.json")
            self.assertEqual(demo["result"], read(folder / "ppo_22_2.eval")[0])
            rows = demo["frames"]
            self.assertEqual([r["ms"] for r in rows], list(range(20, 3001, 20)))
            self.assertGreater(rows[4]["normal_z"], 0.98)
            self.assertLess(rows[76]["normal_z"], -0.98)
            self.assertGreater(rows[76]["height_mm"], 70)
            self.assertTrue(all(min(r["forces"]) >= 0.01 for r in rows[19:]))
            self.assertTrue(
                all(r["spin_deg"] >= 360 and r["speed"] < 0.5 for r in rows[-5:])
            )

    def test_stats(self):
        for s in ("flat", "post"):
            self.assertEqual(audit(s), read(ROOT / "stats.json")[s])

    def test_screw(self):
        from screw import Screw

        self.assertEqual(audit("screw"), read(ROOT / "stats.json")["screw"])
        self.assertEqual(audit("filtered"), read(ROOT / "stats.json")["filtered"])
        t = Screw(1)
        m = t.p.m
        for name in ["thread", "advance"]:
            self.assertNotIn(m.joint(name).id, m.actuator_trnid[:, 0])
        r = episode(t, 0, lambda _: np.zeros(4))
        self.assertTrue(r["ok"])
        self.assertAlmostEqual(r["depth_mm"], 1.5 * r["turn"] / 360, delta=0.08)
        self.assertLess(r["pitch_error_mm"], 0.08)
        m.geom_contype[t.p.tips] = 0
        m.geom_conaffinity[t.p.tips] = 0
        r = episode(t, 0, lambda _: np.zeros(4))
        self.assertFalse(r["ok"])
        self.assertLess(abs(r["turn"]), 5)
