from pathlib import Path
import json, csv, numpy as np
from scipy.stats import t

F = [json.loads(Path(f"factor{i:02}.json").read_text()) for i in range(30)]
with open("factor.csv", "w", newline="") as f:
    w = csv.writer(f, lineterminator="\n")
    w.writerow(
        [
            "cell",
            "stratum",
            "joint-greedy",
            "joint-early",
            "joint-skip",
            "both-early-late+skip",
            "lower95_interaction",
            "upper95_interaction",
            "early-skip",
            "late-skip",
        ]
    )
    for cell in F[0]:
        for j, g in [(0, "all"), (8, "jump"), (9, "other"), (1, "d0")]:
            z = {
                k: np.array([a[cell][k][1][j][0] * 100 for a in F]) for k in F[0][cell]
            }
            a = z["safe_joint"]
            I = z["both"] - z["early"] - z["late"] + z["skip"]
            h = t.ppf(0.975, 29) * I.std(ddof=1) / np.sqrt(30)
            r = [
                *(np.mean(a - z[b]) for b in ["safe_greedy", "early", "skip"]),
                I.mean(),
                I.mean() - h,
                I.mean() + h,
                (z["early"] - z["skip"]).mean(),
                (z["late"] - z["skip"]).mean(),
            ]
            w.writerow([cell, g, *r])
            if g in ["all", "jump"]:
                print(cell, g, np.round(r, 4))
for noise in [0, 1]:

    def dif(cell):
        def arm(k):
            return np.array([a[cell][k][1][8][0] * 100 for a in F])

        return np.stack(
            [
                arm("late") - arm("early"),
                arm("both") + arm("skip") - arm("early") - arm("late"),
            ]
        )

    delta = dif(str((0.24, noise))) - dif(str((0, noise)))
    print(noise, delta.mean(1), t.ppf(0.975, 29) * delta.std(1, ddof=1) / np.sqrt(30))
