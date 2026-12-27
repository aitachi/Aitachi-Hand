"""Off-grid friction and held-out GPU calibration audit."""

import numpy as np

import nx_control as ctl
from cg import read, write
from nx_control import OUT, probe
from nx_eval import arm, evaluate

EXTRA = ((1.04, 0.002), (1.16, 0.002), (1.2, 0.0017), (1.2, 0.0026), (1.08, 0.0025))


def audit():
    rng = np.random.default_rng(802)
    y = rng.uniform([0.94, 0.00125], [1.26, 0.00325], (512, 2))
    x = np.array([probe(*pair) for pair in y]) + rng.normal(size=y.shape) * [
        0.013,
        0.003,
    ]
    logs = []
    for f in [OUT / "audit" / "fit_0.json", *sorted(OUT.glob("fit_*.json"))]:
        r = read(f)
        pred = (
            np.c_[(x - r["mean"]) / r["std"], np.ones(len(x))] @ np.array(r["w"]).T
        ) * [0.16, 0.001] + [1.1, 0.00225]
        logs.append({"seed": r["seed"], "mae": np.abs(pred - y).mean(0).tolist()})
    write(OUT / "calibration.json", logs)


if __name__ == "__main__":
    audit()
    ctl.FRICTION = ctl.FRICTION + EXTRA
    evaluate(
        "material",
        range(25, 32),
        [arm(str(s), s, kind="brake", hint="match") for s in [0, 11]],
        5,
        6200000,
        indices=range(5, 10),
    )
