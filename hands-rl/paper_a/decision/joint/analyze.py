from ref import *
import csv, hashlib
from scipy.stats import t


def put(file, rows):
    with open(file, "w", newline="", encoding="utf8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerows(rows)


log = [
    [
        "round",
        "algorithm",
        "pairs",
        "net",
        "lower10",
        "fees",
        "wins",
        "steps_per_fit",
        "seconds",
        "plan",
        "review",
    ]
]
tasks = [["algorithm", "regime", "arm", "net", "lower10", "fees"]]
summary = [
    ["algorithm", "contrast", "delta", "lower", "upper", "boot025", "boot975", "wins"]
]
rng = np.random.default_rng(210)
total = 0
for r in range(1, 21):
    p = Path(f"r{r:02}")
    plan = json.loads((p / "plan.json").read_text())
    source = (
        next(
            (
                Path(f"r{j:02}_train.py")
                for j in (1, 2, 6, 11, 14, 15, 17)
                if j == max(i for i in (1, 2, 6, 11, 14, 15, 17) if i <= r)
            ),
            None,
        )
        if r != 20
        else Path("train.py")
    )
    raw = source.read_text().encode()
    # Early PowerShell snapshots had one final CRLF. Preserve the original byte digests.
    if r <= 5:
        raw = raw.rstrip(b"\n") + b"\r\n"
    assert hashlib.sha256(raw).hexdigest() == (p / "source.txt").read_text(), p
    if r < 20:
        rev = json.loads((p / "review.json").read_text())
        assert (
            hashlib.sha256((p / "stats.json").read_text().encode()).hexdigest()
            == rev["sha256"]
        )
        assert rev["next"] == Path(f"r{r + 1:02}/plan.json").read_text()
    for alg, a in json.loads((p / "stats.json").read_text()).items():
        z = json.loads((p / (alg + ".json")).read_text())
        s = len(a["paired"])
        total += 4 * s
        assert z["steps"] == 602112
        log.append(
            [
                r,
                alg,
                s,
                *a["mean"],
                a["wins"],
                z["steps"],
                z["seconds"],
                plan["reason"],
                rev["assessment"] if r < 20 else "See final report",
            ]
        )
        if r == 2:
            assert np.max(np.abs(a["paired"])) == 0
        if r != 20:
            continue
        net, ref = scores(z, "eval"), scores(z, "ref")
        assert np.allclose(list(ref.values())[0][0], list(ref.values())[0][1])
        for k, v in net.items():
            for name, b in zip(["base", "joint", "model"], [v[0], v[1], ref[k][0]]):
                tasks.append([alg, k, name, *b.mean(0)])
        d = np.mean([v[1] - v[0] for v in net.values()], 0)
        assert np.allclose(d, a["paired"])
        m = np.mean([v[1] - ref[k][0] for k, v in net.items()], 0)
        for name, u in zip(["net", "tail", "vs_model"], [d[:, 0], d[:, 1], m[:, 0]]):
            e = t.ppf(1 - 0.025 / 9, s - 1) * u.std(ddof=1) / np.sqrt(s)
            b = np.quantile(rng.choice(u, (20000, s)).mean(1), [0.025, 0.975])
            summary.append(
                [
                    alg,
                    name,
                    u.mean(),
                    u.mean() - e,
                    u.mean() + e,
                    *b,
                    int((u > 0).sum()),
                ]
            )
            print(alg, name, np.round([u.mean(), u.mean() - e, u.mean() + e], 5))
print(total, total * 602112)
put("rounds.csv", log)
put("results.csv", summary)
put("regimes.csv", tasks)
