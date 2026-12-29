"""Hold 1 ms integration and the first 300 commands fixed. Shift command phase thereafter."""

import gzip
import json
from functools import partial
from multiprocessing import Pool

import numpy as np

import gx_contact
import hx_loop
from hx_limit import OUT, Adaptive, engine, p, prepare, shaped
from hx_support140 import Slew


def phase_command(original, e, phase, frames, scale, track):
    def apply(hand, u, gain):
        if e.i < 300 or phase == -1 or e.i % 2 == phase:
            frames.append(e.i)
            actual = list(gain)
            if e.i >= 300:
                actual[0] = np.asarray(gain[0]) * scale
                track.append(float(np.sqrt(np.mean((u[:16] - e.x[e.i - 1, :16]) ** 2))))
            original(hand, u, actual)

    return apply


def run(c):
    if not p.isConnected():
        p.connect(p.DIRECT)
    e = engine(c[0]) if c[-1] == "round" else shaped(c[0], c[-1])
    old = hx_loop.physics
    original = gx_contact.command
    traces = []
    try:
        for sub, hold, mode, scale in (
            (2, h, 3, k) for h in (-1, 0, 1) for k in (0.75, 1.0, 1.25)
        ):
            track = []
            frames = []
            gx_contact.command = phase_command(original, e, hold, frames, scale, track)
            loads = []
            hx_loop.physics = partial(
                gx_contact.physics, substeps=sub, hold=1, loads=loads
            )
            e.backend = Adaptive(c, 0.16)
            e.backend.soft = 3000
            ctrl = Slew(mode)
            z = ctrl.run(c)
            assert len(loads) == z["steps"] * sub
            assert np.allclose(np.array(loads)[sub - 1 :: sub], e.x[: e.i, 29:32])
            assert frames == [
                i for i in range(e.i) if i < 300 or hold == -1 or i % 2 == hold
            ]
            traces.append(
                [
                    sub,
                    hold,
                    mode,
                    z,
                    loads,
                    [t[:2] for t in ctrl.tape],
                    frames,
                    scale,
                    track,
                ]
            )
    finally:
        e.backend = None
        hx_loop.physics = old
        gx_contact.command = original
    return [c, traces]


if __name__ == "__main__":
    shapes = ["round", "hex"]
    prepare([26, 30], shapes)
    cases = [
        (d, j, 143000000 + d * 1000 + j * 100 + k * 10 + i, 20, "cal", "predict", s)
        for d in (26, 30)
        for j in (0, 3)
        for k, s in enumerate(shapes)
        for i in range(2)
    ]
    with Pool(4) as pool:
        rows = pool.map(run, cases, chunksize=1)
    (OUT / "servo143.json.gz").write_bytes(
        gzip.compress(
            json.dumps(rows, separators=(",", ":"), allow_nan=False).encode(), mtime=0
        )
    )
