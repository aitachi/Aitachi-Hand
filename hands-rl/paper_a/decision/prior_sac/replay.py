"""Replay independent evaluation calls with saved weights, check sorted lower decile."""

from run import source
import json, torch as t, numpy as np, math
from pathlib import Path

s = source()
D = "cuda"
cfg = json.loads(Path("r01/plan.json").read_text())
t.backends.cuda.matmul.allow_tf32 = True
exec(s[s.index("S = cfg.get") : s.index("for ai, alg")])
pi = Net(F)
pi.load_state_dict(t.load("r01/sac.pt", weights_only=True))
z = json.loads(Path("r01/sac.json").read_text())
for j, k in enumerate(
    ["valid", "source", "shock", "delay", "reverse", "lag1", "inertia", "inventory"]
):
    for key, rule in [
        ("eval", "net"),
        (
            "ref",
            lambda x: (x[:, :, 3:4] * x[:, :, 4:5] * arms([0.5, 1.0] * 4)).clamp(0, 1),
        ),
    ]:
        t.manual_seed(8136711 + j * 10000)
        _, y, c = rollout(4000, k, rule)
        yy = y.cpu().numpy().astype(float)
        cc = c.cpu().numpy().astype(float)
        v = np.column_stack(
            [yy.mean(1), np.sort(yy, axis=1)[:, :400].mean(1), cc.mean(1)]
        )
        np.testing.assert_allclose(v, z[key][k], rtol=2e-6, atol=2e-6)
print("PASS all actors and rules, validation and seven tests")
