import unittest

import numpy as np

from five_audit import valid
from gx_eval import cases
from hx_audit import audit, get
from hx_panel import panel


class Handoff(unittest.TestCase):
    def test_reconstruction(self):
        self.assertEqual(audit(), get("summary"))

    def test_disjoint(self):
        old = {v[2] for v in cases(range(25, 32))}
        main = {v[2] for v in panel()}
        self.assertEqual(len(main), 560)
        self.assertFalse(old & main)
        for label in ["interlock", "stride", "confirm"]:
            fresh = {v[0]["case"][2] for v in get(label)}
            self.assertFalse(main & fresh)
            main.update(fresh)

    def test_offline(self):
        for r in get("offline"):
            self.assertFalse(valid(r))
            self.assertTrue(r["clear"] and 360 <= r["spin"] <= 370)
            self.assertLess(r["min_pairs"], 2)
            self.assertGreater(r["peak"], 6)

    def test_render(self):
        from PIL import Image

        from hx import OUT

        for file in ("handoff.gif", "offline.gif"):
            with Image.open(OUT / file) as im:
                self.assertEqual(im.n_frames, 164)
                for i in range(im.n_frames):
                    im.seek(i)
                    im.load()
                    self.assertEqual(im.size, (824, 368))

    def test_termination(self):
        self.assertEqual([valid(v) for v in get("demo")], [True, False])
        for name in ["closed", "closed_force"]:
            for row in get(name):
                self.assertTrue(all(np.isfinite(v["peak"]) for v in row[1:]))
