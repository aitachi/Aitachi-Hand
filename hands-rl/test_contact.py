import unittest
import numpy as np
from strict_four import Task, BASE, rollout, valid, OUT
from audit_contact import read, stats
from four import make, run


class ContactTests(unittest.TestCase):
    def test_false_positives(self):
        count = [5] * 4
        cycles = [3] * 4
        work = [2e-6] * 4
        self.assertTrue(valid(count, cycles, work))
        for i in range(4):
            for values, bad in [(count, 4), (cycles, 2), (work, 1e-6)]:
                saved = values[i]
                values[i] = bad
                self.assertFalse(valid(count, cycles, work))
                values[i] = saved

    def test_sampling_does_not_move_coin(self):
        t = Task(record=True)
        row = rollout(t, 41001, lambda _: np.zeros(6))
        old = run(make(), BASE, 41001, 150)
        self.assertAlmostEqual(old["deg"], row["deg"], places=3)
        self.assertEqual(old["push"], row["push"])
        self.assertEqual(len(t.loads), row["steps"] * 10 + 2)
        self.assertEqual(t.e.core.model.opt.timestep, 0.002)
        self.assertEqual(t.e.core.frame_skip, 10)
        self.assertEqual(t.e.max_steps, 150)
        self.assertFalse(t.e.core.data.xfrc_applied.any())

    def test_demo(self):
        data = read(OUT / "final/demo.json")
        r = data["result"]
        rows = read(OUT / "final" / (data["policy"] + ".eval"))
        self.assertEqual(next(x for x in rows if x["ok"]), r)
        self.assertEqual(len(data["loads"]), r["steps"] * 10 + 2)
        self.assertGreaterEqual(min(data["loads"]), 0.001)
        self.assertEqual(min(data["loads"]), r["min_N"])
        counts = np.zeros(4, int)
        periods = [set() for i in range(4)]
        work = np.zeros(4)
        for i, g in enumerate(data["frames"]):
            self.assertEqual(data["loads"][1 + 10 * i : 11 + 10 * i], g["loads_N"])
            torque = np.array(g["torque_Nm"])
            active = (torque > 1e-6) & np.array(g["contact"]) & (g["delta"] > 1e-4)
            counts += active
            work += np.maximum(0, torque) * max(0, g["delta"])
            for j in np.flatnonzero(active):
                periods[j].add(i // 8)
            self.assertEqual(g["push"], counts.tolist())
        np.testing.assert_allclose(work * 1e6, r["work_uJ"])
        self.assertEqual(counts.tolist(), r["push"])
        self.assertEqual(list(map(len, periods)), r["cycles"])
        for g in data["frames"][-5:]:
            self.assertGreaterEqual(g["deg"], 360)
            self.assertLess(np.linalg.norm(g["vel"][:3]), 0.02)
            self.assertLess(np.linalg.norm(g["vel"][3:]), 0.5)
        self.assertLessEqual(r["steps"], 150)

    def test_original_cohort(self):
        old = read(OUT.parent / "four_eval.json")
        replay = read(OUT / "final/legacy_replay.json")
        self.assertEqual([r["seed"] for r in replay], list(range(41000, 41100)))
        previous = {
            r["seed"]
            for r in old
            if r["success"] and r["steps"] <= 150 and not r["air"]
        }
        self.assertEqual(len(previous), 43)
        self.assertEqual(
            sum(r["lost"] > 0 and r["seed"] in previous for r in replay), 33
        )
        self.assertEqual(sum(r["ok"] for r in replay), 10)

    def test_archives(self):
        for key, start in [("first", 43000), ("final", 44000), ("stress", 45000)]:
            observed = stats(OUT if start == 43000 else OUT / "final", start)
            self.assertEqual(observed, read(OUT / "summary.json")[key])
