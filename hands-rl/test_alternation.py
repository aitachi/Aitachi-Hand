"""Alternation requires at least one complete triplet of real releases."""

import unittest

import numpy as np

import air_turn
import bare


class AlternationTest(unittest.TestCase):
    def test_release_evidence(self):
        for order in (
            (),
            (1,),
            (1, 2),
            (1, 2, 1),
            (1, 2, 0),
            (1, 2, 0, 1),
            (1, 2, 0, 2),
        ):
            x = np.zeros((600, 43))
            x[:, 29:32] = 1
            for n, j in enumerate(order):
                start = 330 + 30 * n
                x[start : start + 15, 29 + j] = 0
                x[start, 38 + j] = 0.2
            for score in (air_turn.score, bare.score):
                with self.subTest(score=score.__module__, order=order):
                    z = score(x)
                    self.assertEqual(sum(z["swaps"]), len(order))
                    self.assertEqual(z["alternate"], order in ((1, 2, 0), (1, 2, 0, 1)))
                    self.assertFalse(z["ok"])
