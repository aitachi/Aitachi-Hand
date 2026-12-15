import json
import unittest
from unittest.mock import patch

import numpy as np
import grip_train
from audit_grip import audit, D
from high_grip import action


class HighGripTests(unittest.TestCase):
    def test_evaluation_artifacts(self):
        r = audit()
        self.assertEqual(r["linux"]["paired"], 100)
        for method in ("ppo", "sac", "cem"):
            for k in ("strict", "initial"):
                a = r[k][method]
                self.assertLessEqual(a["three"]["hits"], a["six"]["hits"])
                self.assertEqual(len(a["training"]), 3)

    def test_strict_servo_and_physics(self):
        with (
            patch.object(grip_train, "FAST", True),
            patch.object(grip_train, "OUT", D / "strict"),
        ):
            g = grip_train.Grip(horizon=150)
            obs, _ = g.reset(seed=30000)
            residual = grip_train.policy("cem", 11)(obs)
            g.set_cycle(residual)
            e = g.env
            self.assertTrue(
                np.allclose(e.core.model.geom_friction[list(e.palm) + [e.coin], 0], 1.2)
            )
            self.assertEqual(e.max_steps, 150)
            for _ in range(150):
                before = e.core.commanded_target.copy()
                _, _, done, tr, info = e.step(action(e, g.cycle))
                self.assertFalse(
                    e.core.data.xfrc_applied.any() or e.core.data.qfrc_applied.any()
                )
                self.assertLessEqual(
                    np.max(abs(e.core.commanded_target - before)), 0.150001
                )
                if done or tr:
                    break
            self.assertTrue(info["is_success"])
            self.assertGreaterEqual(e.still, 5)
            self.assertLessEqual(info["spin_deg"], -360)

    def test_stability_counter(self):
        data = json.loads((D / "strict/cem_11.eval").read_text())
        self.assertTrue(
            all(r["still"] >= 5 and r["steps"] <= 150 for r in data if r["strict"])
        )
        self.assertTrue(
            any(
                r["deg3"] is not None and r["deg3"] >= 360 and not r["strict"]
                for r in data
            )
        )


if __name__ == "__main__":
    unittest.main()
