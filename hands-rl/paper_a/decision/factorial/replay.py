"""Replay all 40 frozen actors. No optimizer steps."""

from pathlib import Path
import math, hashlib, json, numpy as np, torch as t

s = Path("../joint/train.py").read_text()
assert (
    hashlib.sha256(s.encode()).hexdigest()
    == json.loads(Path("lock.json").read_text())["../joint/train.py"]
)
cfg = json.loads(Path("r01/plan.json").read_text())
D = "cpu"
t.set_num_threads(2)
exec(s[s.index("S = cfg.get") : s.index("for ai, alg")])
alg = "sac"
pi = Net(F)
pi.load_state_dict(t.load("r01/sac.pt", map_location=D, weights_only=True))
z = json.loads(Path("r01/sac.json").read_text())
for j, k in enumerate(
    ["valid", "source", "shock", "delay", "reverse", "lag1", "inertia", "inventory"]
):
    t.manual_seed(4166911 + 10000 * j)
    _, y, c = rollout(4000, k, "net")
    # Check the mean of the lowest 400 returns using a full independent sort.
    v = np.column_stack(
        [
            y.numpy().mean(1),
            np.sort(y.numpy(), axis=1)[:, :400].mean(1),
            c.numpy().mean(1),
        ]
    )
    np.testing.assert_allclose(v, z["eval"][k], rtol=2e-6, atol=2e-6)
print("PASS 40 actors x 8 splits x 4000 paths. Means, sorted tails and costs.")
import csv

rows = []
for j, k in enumerate(
    ["valid", "source", "shock", "delay", "reverse", "lag1", "inertia", "inventory"]
):
    t.manual_seed(4166911 + 10000 * j)
    _, y, c = rollout(
        4000,
        k,
        lambda x: (x[:, :, 3:4] * x[:, :, 4:5] * arms([0.5, 1.0, 0.5, 1.0])).clamp(
            0, 1
        ),
    )
    a = stats(y, c).numpy().reshape(4, 10, 3)
    if j == 0:
        picks = (a[:2, :, 0] + 0.1 * a[:2, :, 1]).argmax(0)
        continue
    rule = a[picks, np.arange(10)]
    joint = np.array(z["eval"][k]).reshape(4, 10, 3)[3]
    rows.append([k, *rule.mean(0), *(joint - rule).mean(0)])
print("post hoc net, tail, fee and gaps", np.array([r[1:] for r in rows]).mean(0))
with open("rule.csv", "w", newline="") as f:
    csv.writer(f, lineterminator="\n").writerows(
        [["regime", "net", "tail", "fee", "joint_minus_rule", "tail_diff", "fee_diff"]]
        + rows
    )
