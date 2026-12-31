"""Re-evaluate saved final actors using the frozen simulator and generator."""

import torch as t, sys, json
from pathlib import Path
import numpy as np

# Use definitions only, never execute training.
src = Path("train.py").read_text()
print(src.split("for ai, alg")[0][-50:])
assert "for ai, alg" in src
defs = (
    src[: src.index("r = int(sys.argv")]
    + "\ncfg=json.loads(Path('r20/plan.json').read_text())\n"
    + src[src.index("S = cfg.get") : src.index("for ai, alg")]
)
exec(defs)
for alg in ["ppo", "sac", "td3"]:
    pi = Net(F)
    pi.load_state_dict(t.load("r20/" + alg + ".pt", weights_only=True))
    z = json.loads(Path("r20/" + alg + ".json").read_text())
    for j, task in enumerate(z["eval"]):
        t.manual_seed(z["seed"] + 1000000 + j * 10000)
        _, y, c = rollout(4000, task, "net")
        np.testing.assert_allclose(
            stats(y, c).cpu().numpy(), z["eval"][task], atol=2e-5
        )
    print("PASS", alg)

from ref import scores
import csv

baselines = [["algorithm", "policy", "net", "tail", "fee"]]
for name in ["ppo", "sac", "td3"]:
    z = json.loads(Path("r20/" + name + ".json").read_text())
    for label, function in [
        ("constant", lambda x: arms([0.0, 0.25, 0.0, 0.25]).expand_as(x[:, :, :1])),
        (
            "heuristic",
            lambda x: (x[:, :, 3:4] * x[:, :, 4:5] * arms([0.5, 1.0, 0.5, 1.0])).clamp(
                0, 1
            ),
        ),
    ]:
        z[label] = {}
        for j, task in enumerate(z["eval"]):
            t.manual_seed(z["seed"] + 1000000 + j * 10000)
            _, y, c = rollout(4000, task, function)
            z[label][task] = stats(y, c).cpu().tolist()
    for key, i in [
        ("eval", 0),
        ("eval", 1),
        ("ref", 0),
        ("constant", 0),
        ("heuristic", 0),
    ]:
        vals = np.mean([a[i] for a in scores(z, key).values()], (0, 1))
        print(name, key, i, vals)
        baselines.append([name, ("joint" if i else key), *vals])
with open("diagnostic.csv", "w", newline="") as f:
    csv.writer(f, lineterminator="\n").writerows(baselines)
