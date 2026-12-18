import json
import sys

import numpy as np

from bare import OUT, Engine


def run(name):
    e = Engine(descent=0 if name == "flat" else 0.0008)
    if name == "tray":
        e.m.geom("stand").size[0] = 0.024
    trials = []
    for seed in range(190000, 190048):
        e.reset(seed, 0.00045, 0.00018)
        for _ in range(20):
            if e.step(np.zeros(3))[2]:
                break
        trials.append(dict(sample=seed, **e.result))
    (OUT / f"{name}_sensor.json").write_text(json.dumps(trials, indent=1))
    print(name, sum(r["ok"] for r in trials), sum(r["clear"] for r in trials))


if __name__ == "__main__":
    run(sys.argv[1])
