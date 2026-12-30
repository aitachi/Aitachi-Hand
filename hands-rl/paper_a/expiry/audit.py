import csv, json, torch as t
from trial import data, train, forecast

cfg = json.load(open("lock.json"))["cfg"]
with open("calibration.csv", "w", newline="") as f:
    w = csv.writer(f, lineterminator="\n")
    w.writerow(["seed", "target", "bin", "n", "pred", "real", "brier"])
    for i in range(30):
        seed = 28000000 + i * 12
        tr = data(seed, range(4), 1024)
        te = data(seed + 8, [6, 7, 8], 1024, True)
        x, h, y, s, d, task, ev, l = te
        assert t.equal(h[d > 0, 0], h[d > 0, 1])
        assert t.equal(y[d == 1, ::2], y[d == 1, 1::2])
        alt = (
            x,
            h,
            1 - y,
            1 - s,
            d,
            task + 3,
            ev + 1,
            t.cat([l[:, :1], 1 - l[:, 1:]], 1),
        )
        tr, a, b = forecast(tr, (tr, te, alt))
        assert t.equal(a[0], b[0]) and t.equal(a[1], b[1])
        p, q = train(tr, a, b, cfg, "joint")
        g, _ = train(tr, a, b, cfg, "greedy")
        assert t.equal(p, q) and t.equal(p[(d == 0) | (d == 1)], g[(d == 0) | (d == 1)])
        for j in range(2):
            pred = a[0][:, j - 3]
            obs = l[:, j + 1]
            for k in range(10):
                mask = (pred * 10).long().clip(0, 9) == k
                if mask.any():
                    w.writerow(
                        [
                            i,
                            j,
                            k,
                            int(mask.sum()),
                            float(pred[mask].mean()),
                            float(obs[mask].mean()),
                            float((pred[mask] - obs[mask]).square().mean()),
                        ]
                    )
print("PASS pending, horizon, blind labels, endpoint action identity")
