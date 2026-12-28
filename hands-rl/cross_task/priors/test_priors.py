"""Run from this directory after installing the reference control modules."""

import unittest

import prior_full as p
import torch


class PriorTest(unittest.TestCase):
    def test_signals(self):
        for task in p.TASKS:
            x = p.signal(task, 1201, 64, "cpu", 0.18, 8).reshape(16, 9, 64, -1)
            self.assertTrue(torch.equal(x[0, 0], x[15, 0]))
            self.assertTrue(((x[:, 0] >= 0.06) & (x[:, 0] <= 0.18)).all())
            self.assertTrue(
                torch.allclose(x[:, 0] - x[:, 1], torch.full_like(x[:, 0], 0.12))
            )
            self.assertTrue(torch.equal(x[:, 3], x[:, 8]))
            self.assertTrue(torch.equal(x[:4, 4], x[:4, 0]))
            self.assertTrue(torch.equal(x[4:, 4], x[4:, 3]))
            self.assertTrue(torch.equal(x[4:, 5], x[4:, 2]))
            self.assertTrue(torch.allclose(x[:, 6], -x[:, 0]))
            self.assertTrue(torch.allclose(x[:, 7], -x[:, 0] - 0.12))

    def test_reset(self):
        for t in p.TASKS:
            _, obs = p.reset(t, 1201, 64, 9, "cpu")
            self.assertTrue(torch.equal(obs[:64].repeat(9, 1), obs))


if __name__ == "__main__":
    unittest.main()
