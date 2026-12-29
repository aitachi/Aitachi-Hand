"""Attribution, fixed-rule cost frontier and follow-up sensor tests."""

import json

import numpy as np

from audit import interval
from data import PRICE, ROOT, write
from refine import apply, development, panel
from sensor import CONDITIONS

cal, _ = development()
lock = json.loads((ROOT / "refined.json").read_text())
assert lock["k"] == 11


def paired(delta):
    return interval(delta.reshape(5, 10, -1).mean((0, 2)))


def contrasts():
    rows = []
    for name in ["test", "confirm", *CONDITIONS]:
        d = panel(name)
        refined = apply(cal, d, 11)[0].T
        dynamic = apply(cal, d, 20, lock["dynamic_tau"])[0].T
        for a, b, x, y in [
            ("screen", "VT", refined, d["VT"]),
            ("screen", "MM", refined, d["MM"]),
            ("screen", "DD", refined, d["DD"]),
            ("screen", "AS", refined, d["AS"]),
            ("fusion", "VV", d["VT"], d["VV"]),
            ("align", "VU", d["VT"], d["VU"]),
            ("dynamic", "MM", dynamic, d["MM"]),
        ]:
            diff = x - y
            rows.append(
                dict(
                    panel=name,
                    policy=a,
                    ref=b,
                    gross=diff[:, 1].mean(),
                    requests=diff[:, 2].mean(),
                    gains=int((diff[:, 1] > 0).sum()),
                    losses=int((diff[:, 1] < 0).sum()),
                    **paired(diff[:, 0]),
                )
            )
    write("mechanisms", rows)


def amortize():
    rows = []
    for mode in ["test", "confirm"]:
        d = panel(mode)
        x = apply(cal, d, 11)[0].T
        for ref in ["MM", "DD", "VT", "RR", "AS"]:
            y = d[ref]
            delta = x - y
            saved = -delta[:, 2].mean()
            # AS has a pilot. All other listed references have no pilots.
            intercept = delta[:, 0].mean() - PRICE * saved
            for c in [0, 0.005, 0.01, 0.02, 0.05]:
                margin = intercept + c * saved
                # RR and DD on 384 calibration starts per task. Exclude training and model selection.
                sensor = c * (cal["DD"][:, 2].sum())
                rows.append(
                    {
                        "panel": mode,
                        "reference": ref,
                        "price": c,
                        "net_diff": margin,
                        "intercept": intercept,
                        "requests_saved": saved,
                        "crossover": -intercept / saved if saved else "",
                        "calibration_charges": sensor,
                        "episodes_if_sensor_only": int(np.ceil(sensor / margin))
                        if margin > 0
                        else "",
                        "episodes_if_unit_rollout": int(
                            np.ceil((sensor + 2 * len(cal["DD"])) / margin)
                        )
                        if margin > 0
                        else "",
                    }
                )
    write("cost_frontier", rows)


def hold_one_out():
    d = panel("test")
    x = apply(cal, d, 11)[0].T
    rows = []
    for k in ["task", "method"]:
        for g in np.unique(d[k]):
            m = d[k] != g
            for base in ["MM", "DD", "RR"]:
                net = x[:, 0] - d[base][:, 0]
                diff = np.array(
                    [net[m & (d["seed"] == s)].mean() for s in np.unique(d["seed"])]
                )
                rows.append(
                    dict(factor=k, excluded=g, reference=base, **interval(diff))
                )
    write("influence", rows)


if __name__ == "__main__":
    contrasts()
    amortize()
    hold_one_out()
