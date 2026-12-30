import numpy as np, csv, json, itertools
from scipy.stats import t
from pathlib import Path


def read(p):
    return json.load(open(p))


def save(name, head, rows):
    with open(name + ".csv", "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(head.split())
        w.writerows(rows)


def ci(a, tails=0.025):
    m = a.mean(0)
    h = t.ppf(1 - tails, len(a) - 1) * a.std(0, ddof=1) / np.sqrt(len(a))
    return m, m - h, m + h


def table(f):
    return list(csv.DictReader(open(f + ".csv")))


def cols(rows):
    return (
        np.array(
            [
                [float(row[k]) for k in ["net", "success", "reads", "tail"]]
                for row in rows
            ]
        )
        * 100
    )


def subset(rows, **kw):
    return [r for r in rows if all(r[k] == str(v) for k, v in kw.items())]


def factorial(a):
    # rows are independent seeds, 16 columns in binary order
    names = dict(zip([8, 4, 2, 1], "IBRS"))
    effects = {}
    for r in [1, 2, 3, 4]:
        for ids in itertools.combinations(names, r):
            signs = np.prod(
                [[1 if m & b else -1 for m in range(16)] for b in ids], axis=0
            )
            effects["".join(names[b] for b in ids)] = a[:, :16] @ signs / 2 ** (4 - r)
    effects["full-additive"] = a[:, 15] - sum(a[:, b] for b in names) + 3 * a[:, 0]
    return effects


rows = []
for i in range(1, 21):
    rec = read(f"dev{i:02}.json")
    a = np.array([r["values"] for r in rec["z"]]) * 100
    d = a[:, :, 3] - a[:, :, 1]
    rows.append(
        [
            i,
            rec["review"],
            *rec["cfg"],
            *d[:, 0].mean(0),
            d[:, 0, 0].std(ddof=1),
            *d[:, 1:, 0].mean(0),
        ]
    )
save(
    "review",
    "round rationale alpha width beta rho cap rejection net success reads tail sd d0 d4 d8 d12",
    rows,
)
z = [read(f"cell{i:02}.json") for i in range(60)]
a = np.array([v["values"] for v in z]) * 100
accept = np.array([v["accept"] for v in z])
assert a.shape == (60, 5, 17, 4) and np.isfinite(a).all()
assert np.allclose(a[:, 0, :, :3], a[:, 1:, :, :3].mean(1), atol=0.0001)
for i in range(8):
    actual = a[:, 1:, i * 2 + 1]
    expect = np.where(accept[:, :, i, None], a[:, 1:, 2 * i], a[:, 1:, 16])
    assert np.allclose(actual, expect, atol=0.0001)
rows = []
for j, group in enumerate("all d0 d4 d8 d12".split()):
    for k in range(17):
        x = a[:, j, k]
        v = a[:, j, 15] - x
        m, l, h = ci(v, 0.05 / 12)
        mask = format(k, "04b") if k < 16 else "static"
        g = (
            (accept[:, :, k // 2] if not j else accept[:, j - 1, k // 2]).mean()
            if k % 2
            else ""
        )
        rows.append(
            [group, mask, *x.mean(0), *m, l[0], l[1], h[3], sum(v[:, 0] > 0), g]
        )
        if j == 0 and k in (0, 1, 9, 15, 16):
            print(group, mask, np.round(rows[-1][2:-1], 6))
save(
    "results",
    "group mask net success reads tail diff success_diff read_diff tail_diff net_lower success_lower tail_upper wins acceptance",
    rows,
)
rows = []
for key, eff in factorial(a[:, 0, :, 0]).items():
    primary = len(key) == 2 or key in ("IBRS", "full-additive")
    rows.append(
        [
            key,
            "protected" if primary else "exploratory",
            *ci(eff, 0.025 / 8 if primary else 0.025),
            sum(eff > 0),
        ]
    )
    print(key, np.round(rows[-1][2:5], 6))
save("effects", "effect family mean low high wins", rows)
if Path("reach.csv").exists():
    r = table("reach")
    assert len(r) == 20 * 2 * 17 * 2
    out = []
    for scheme in ["source", "target"]:

        def arm(k):
            return cols(subset(r, scheme=scheme, mask=k)).reshape(20, 2, 4).mean(1)

        for k in range(17):
            diff = arm(k) - arm(16)
            out.append(
                [
                    scheme,
                    k,
                    *arm(k).mean(0),
                    *ci(diff[:, 0]),
                    sum(diff[:, 0] > 0),
                    diff[:, 0].min(),
                ]
            )
            if k in (0, 1, 14, 15, 16):
                print(scheme, k, np.round(out[-1][2:], 5))
    save(
        "fetch_summary",
        "calibration mask net success reads tail vs_static lo hi wins worst",
        out,
    )
if Path("external.csv").exists():
    r = table("external")
    motors = table("motors")
    assert len(r) == 27 * 2 * 2 * 2 * 17 and len(motors) == 108
    out = []
    long = []
    for task, alg, p in itertools.product(
        ["walker", "hopper", "ant"], ["ppo", "sac", "td3"], [0, 1]
    ):
        rr = subset(r, task=task, algo=alg, panel=p)
        mm = subset(motors, task=task, algo=alg, panel=p)

        def get(m, k):
            return cols(subset(rr, motor=m, mask=k)).reshape(3, 2, 4).mean(1)

        def clean(m):
            return np.array([float(z["clean_return"]) for z in subset(mm, motor=m)])

        for m in ["base", "dva"]:
            for k in range(17):
                v = get(m, k)
                long.append(
                    [
                        task,
                        alg,
                        p,
                        m,
                        k,
                        *v.mean(0),
                        *(v - get(m, 1)).mean(0),
                        (v - get(m, 16)).mean(0)[0],
                    ]
                )
        A = get("dva", 15)
        g = A - get("dva", 1)
        st = A - get("dva", 16)
        out.append(
            [
                task,
                alg,
                p,
                clean("base").mean(),
                clean("dva").mean(),
                clean("dva").std(ddof=1),
                *A.mean(0),
                *g.mean(0),
                st.mean(0)[0],
                (A - get("base", 15)).mean(0)[0],
                (A - get("base", 1)).mean(0)[0],
                sum(g[:, 0] > 0),
            ]
        )
        print(task, alg, p, np.round(np.array(out[-1][3:])[[0, 1, 7, 11, 12, 13]], 3))
    save(
        "deep_summary",
        "task algorithm panel original clean sd net success reads tail vs_guarded ds dr dt vs_static motor_only total wins",
        out,
    )
    save(
        "deep_cells",
        "task algo panel motor mask net success reads tail vs_guarded ds dr dt vs_static",
        long,
    )
if Path("sweep.csv").exists():
    r = table("sweep")
    assert len(r) == 30 * 4 * 6 * 4
    out = []
    for d, s, g in itertools.product(
        [0, 4, 8, 12],
        [0, 0.07, 0.14, 0.21, 0.28, 0.35],
        ["all", "high", "low", "switch"],
    ):
        rr = subset(r, delay=d, sigma=s, group=g)
        z = np.array(
            [
                [
                    float(z[k])
                    for k in (
                        "late_minus_early",
                        "interaction",
                        "late_minus_skip",
                        "early_minus_skip",
                    )
                ]
                for z in rr
            ]
        )
        assert z.shape == (30, 4)
        out.append([d, s, g, *ci(z[:, 0]), *z[:, 1:].mean(0)])
    save(
        "timing_summary",
        "delay sigma group late_minus_early lo hi interaction late_minus_skip early_minus_skip",
        out,
    )
