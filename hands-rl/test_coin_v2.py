import unittest

import gymnasium as gym
import numpy as np
from gymnasium.utils.env_checker import check_env

from envs.coin_v2 import AitachiCoinV2, controller


class CoinRegression(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.env = AitachiCoinV2()

    def test_gym(self):
        check_env(self.env, skip_render_check=True)
        with gym.make("AitachiCoin-v2") as env:
            obs, _ = env.reset(seed=5)
            self.assertTrue(env.observation_space.contains(obs))

    def test_static_no_reward_farming(self):
        env = self.env
        env.reset(seed=5)
        total = 0
        for _ in range(150):
            _, r, done, timeout, info = env.step(np.zeros(16))
            total += r
            self.assertFalse(done)
        self.assertTrue(timeout)
        self.assertLess(total, 0)
        self.assertLess(abs(info["spin_deg"]), 5)

    def test_roll_settle_and_servo_bounds(self):
        env = self.env
        for seed in [10000, 10001, 10002]:
            env.reset(seed=seed)
            c = env.core
            for _ in range(150):
                before = c.commanded_target.copy()
                _, _, done, tr, info = env.step(controller(env))
                self.assertLessEqual(np.max(abs(c.commanded_target - before)), 0.150001)
                self.assertFalse(c.data.xfrc_applied.any() or c.data.qfrc_applied.any())
                if done or tr:
                    break
            self.assertTrue(info["is_success"])
            self.assertGreaterEqual(env.still, 5)
            self.assertLessEqual(info["spin_deg"], -360)

    def test_change_penalty_and_invalid_action(self):
        env = self.env
        env.reset(seed=11)
        a = np.full(16, 0.01)
        self.assertGreater(env.step(a)[4]["action_change_penalty"], 0.0)
        self.assertEqual(env.step(a)[4]["action_change_penalty"], 0.0)
        with self.assertRaises(ValueError):
            env.step(np.full(16, np.nan))

    def test_drop_overrides_progress(self):
        env = self.env
        env.reset(seed=9)
        env.spin_acc = -7.0
        env.core.data.qpos[env.core.object_qpos_adr + 2] += 0.060
        _, _, done, _, info = env.step(np.zeros(16))
        self.assertTrue(done and info["drop"])
        self.assertFalse(info["is_success"])


if __name__ == "__main__":
    unittest.main()
