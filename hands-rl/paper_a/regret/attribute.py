import json, csv, torch as t
from learn import compare, forecast, view, outcomes, data

cfg = json.load(open("lock.json"))["cfg"]
with open("attribute.csv", "w", newline="") as f:
    w = csv.writer(f, lineterminator="\n")
    w.writerow(
        "seed delay observed_delta fitting selection switch_rate conditional_gain".split()
    )
    for i in range(30):
        seed = 31600000 + 12 * i
        tr = data(seed, range(4), 1024)
        va = data(seed + 4, [4, 5], 1024)
        te = data(seed + 8, [6, 7, 8], 2048, True)
        tr, va, te = forecast(tr, (tr, va, te))
        for j in range(4):
            a, b, c = [view(x, x[4] == j / 3) for x in [tr, va, te]]
            q = compare(a, b, c, cfg, True, True)
            u = outcomes(c, q)[:, :, 0] * 100
            g, h, hg, gh = u[:, 2:].unbind(1)
            fit = 0.5 * (hg - g + h - gh)
            choice = 0.5 * (gh - g + h - hg)
            switch = q[:, 2] != q[:, 3]
            w.writerow(
                [
                    i,
                    4 * j,
                    float((h - g).mean()),
                    float(fit.mean()),
                    float(choice.mean()),
                    float(switch.float().mean()),
                    float((h - g)[switch].mean()) if switch.any() else 0,
                ]
            )
        f.flush()
