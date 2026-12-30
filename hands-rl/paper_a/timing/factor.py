# Diagnostic only. Reuse training and validation streams across the four cells.
import trial as m
import sys, json, time
from pathlib import Path

base = m.simulate
cfg = json.load(open("lock.json"))["cfg"]
for i in map(int, sys.argv[1:]):
    rows = {}
    for shock in (0, 0.24):
        for noise in (0, 1):

            def sim(lib, n, seed, s, d, shift, mass, r, v, damp):
                if mass > 1:
                    s = shock
                    if not noise:
                        r, v = 1.0, 0.0
                return base(lib, n, seed, s, d, shift, mass, r, v, damp)

            m.simulate = sim
            rows[str((shock, noise))] = m.evaluate(19400000 + 12 * i, cfg, True, 512)
    Path("factor%02d.json" % i).write_text(json.dumps(rows))
    print(i, flush=True)
