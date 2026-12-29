"""Full 2x2 panel only. Separate learning-rate and trust-region effects."""

import csv
from itertools import product
from pathlib import Path

import numpy as np

D = Path(__file__).resolve().parent


def contrast(a):
    # task, seed, learning rate (standard then half), method (SAC then TR)
    assert a.shape == (5, 3, 2, 2) and np.isfinite(a).all()
    sac = a[:, :, 1, 0] - a[:, :, 0, 0]
    tr = a[:, :, 1, 1] - a[:, :, 0, 1]
    standard = a[:, :, 0, 1] - a[:, :, 0, 0]
    half = a[:, :, 1, 1] - a[:, :, 1, 0]
    assert np.allclose(tr - sac, half - standard)
    return {
        "sac_lr": sac,
        "tr_lr": tr,
        "tr_standard": standard,
        "tr_half": half,
        "interaction": tr - sac,
    }


def main():
    from audit_cpu133 import full, half, methods, seeds, tasks

    if len(half) != 30:
        print("Pending full panel", len(half), "/ 30")
        return
    assert full.keys() == half.keys()
    out = [
        [
            "arm",
            "effect",
            "task",
            "mean_pp",
            "s1201",
            "s1202",
            "s1203",
            "two_sided_flip",
        ]
    ]
    for arm, k in [("native", 8), ("prior", 1), ("reversed", 7)]:
        a = 100 * np.array(
            [
                [
                    [
                        [np.mean(g[t, m, s][0]["ok"][k]) for m in methods]
                        for g in (full, half)
                    ]
                    for s in seeds
                ]
                for t in tasks
            ]
        )
        for label, diff in contrast(a).items():
            for t, v in zip((*tasks, "macro"), [*diff, diff.mean(0)], strict=True):
                flips = np.array(list(product((-1, 1), repeat=3))) @ v
                p = np.mean(abs(flips) >= abs(v.sum()) - 1e-10)
                out.append([arm, label, t, v.mean(), *v, p])
                if arm == "native" and t == "macro":
                    print(label, out[-1][3:])
    with (D / "interaction140.csv").open("w", newline="") as f:
        csv.writer(f, lineterminator="\n").writerows(out)


if __name__ == "__main__":
    main()
