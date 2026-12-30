from scipy.stats import t
import numpy as np, json, sys

sys.path.insert(0, "../frontier")
from inference import select, write, NAMES, GRID

from pathlib import Path

R = Path("runs")


from report_utils import paired

a = np.array(
    [
        [json.load(open(R / f"rep{s}_{k}.json"))["rows"] for k in [0, 1, 8]]
        for s in range(1, 13)
    ]
)
rows = []
for i, k, j, m in np.ndindex(2, 2, 6, 5):
    x = a[:, 0, i, j, m]
    y = a[:, k + 1, i, j, m]
    rows.append(
        dict(
            shift=i,
            draws=[1, 8][k],
            family=(["all"] + NAMES)[j],
            metric=["net", "success", "saving", "tail", "harm"][m],
            exact=x.mean(),
            sample=y.mean(),
            **paired(x - y),
        )
    )
write("gradient.csv", rows)
if (R / "motor1.npz").exists():
    b, c = [np.load(R / f"motor{i}.npz") for i in (0, 1)]
    assert np.array_equal(b["hist"][:, 0], c["hist"][:, 0])
    v = [x["early"].astype(float).mean((0, 4)) * 100 for x in (b, c)]
    write(
        "motor.csv",
        [
            dict(
                method=NAMES[j],
                metric=["score", "success"][m],
                base=v[0][m, j].mean(),
                cross=v[1][m, j].mean(),
                **paired(v[1][m, j] - v[0][m, j]),
            )
            for j, m in np.ndindex(3, 2)
        ],
    )
if not (R / "counts.npy").exists():
    sys.exit()
cnt = np.load(R / "counts.npy")
records = []
panel = []
dec = {}
for r, x in enumerate(cnt):
    for kind in ["marginal", "joint"]:
        p, q, z, u = select(x.sum(0), kind)
        dec[r, kind] = p, q
        print(r, kind, (q > 0).reshape(4, 5, 2).sum((0, 2)), (q > 0).sum())
        for d, g in np.ndindex(4, 10):
            k = p[d, g]
            risk = (GRID + q[d, g] * u[d, :, k, g] / 0.02).min(1).max()
            assert risk <= 0.15000001
            records.append(
                dict(
                    menu=r,
                    test=kind,
                    delay=d * 4,
                    family=NAMES[g // 2],
                    load=g % 2,
                    chosen=k,
                    q=q[d, g],
                    risk=risk,
                )
            )
        for d, l, k, g in np.ndindex(4, 2, 4, 10):
            ix = d, l, k, g
            panel.append(
                dict(
                    menu=r,
                    test=kind,
                    delay=d * 4,
                    law=l,
                    plan=k,
                    family=NAMES[g // 2],
                    load=g % 2,
                    **dict(
                        zip(
                            ["n", "harm", "rescue", "repeat", "skip", "changed"],
                            x.sum(0)[ix][:6],
                        )
                    ),
                    **{key: val[ix] for key, val in z.items()},
                )
            )
write("decisions.csv", records)
write("bounds.csv", panel)
clusters = []
rows = []
for domain in ["panel", "arm"]:
    files = sorted(R.glob(domain + "*.npz"))
    if len(files) != (8 if domain == "panel" else 4):
        continue
    stack = []
    for f in files:
        z = dict(np.load(f))
        n = len(z["method"])
        z["delay"] = np.full(
            n, int(f.stem[5]) if domain == "panel" else int(f.stem[3:]) // 4
        )
        stack.append(z)
    data = {
        k: np.concatenate([z[k] for z in stack])
        for k in ("ok", "y", "method", "new", "delay", "hit", "task")
    }
    a, cap, fix, none, force = data["new"].T
    method = data["method"]
    d = data["delay"]
    g = method * 2 + data["hit"]
    cases = dict(
        early=4,
        always_blend=5,
        early_learn=force,
        no_orders=none,
        flex=a,
        capped=cap,
        cap_blend=fix,
        strip=a // 2 * 2,
    )
    if domain == "panel":
        cases.update(
            {
                k: np.concatenate([z[k] for z in stack])
                for k in ["blind", "plain", "single"]
            }
        )
        for (r, kind), (p, q) in dec.items():
            acts = np.concatenate([z["prev" if not r else "new"] for z in stack])
            cases[f"deploy{r}_{kind}"] = (
                acts[np.arange(len(g)), p[d, g]],
                q[d, g],
                force if r == 2 else 4,
            )
    ix = np.arange(len(g))
    for name, val in cases.items():
        act, q, ref = val if isinstance(val, tuple) else (val, 1, 4)
        success = data["ok"][ix, ref] + q * (data["ok"][ix, act] - data["ok"][ix, ref])
        delta = success - data["ok"][:, 4]
        y = (
            data["y"][ix, ref]
            + q * (data["y"][ix, act] - data["y"][ix, ref])
            - data["y"][:, 4]
        )
        save = q * (1.0 * (act < 2) - (act >= 6))
        stats = np.stack(
            [
                success,
                delta,
                y + save * 0.01,
                np.broadcast_to(save, g.shape),
                np.broadcast_to(q * (act >= 6), g.shape),
                np.broadcast_to(q * (act < 2), g.shape),
                np.maximum(-delta, 0),
            ]
        )
        ns = 3 * 512 if domain == "panel" else 48
        assert np.all(
            method.reshape(-1, 24, 5, ns) == np.arange(5)[None, None, :, None]
        )
        mat = stats.reshape(7, -1, 24, 5, ns).mean((1, 4), dtype=float) * 100
        for j in range(-1, 5):
            part = mat.mean(2) if j == -1 else mat[:, :, j]
            for stat, arr in zip(
                ["success", "change", "net", "saving", "repeat", "skip", "harm"], part
            ):
                half = t.ppf(0.975, 23) * arr.std(ddof=1) / np.sqrt(24)
                clusters.append(
                    dict(
                        domain=domain,
                        policy=name,
                        method=NAMES[j] if j >= 0 else "all",
                        metric=stat,
                        mean=arr.mean(),
                        lo=arr.mean() - half,
                        hi=arr.mean() + half,
                    )
                )
        for group, labels in [("family", method), ("delay", d), ("task", data["task"])]:
            for j in list(np.unique(labels)) + ([-1] if group == "family" else []):
                m = labels == j if j >= 0 else slice(None)
                v = stats[:, m].mean(1, dtype=float) * 100
                rows.append(
                    dict(
                        domain=domain,
                        policy=name,
                        group=group,
                        label=(NAMES[j] if j >= 0 else "all")
                        if group == "family"
                        else j,
                        **dict(
                            zip(
                                [
                                    "success",
                                    "change",
                                    "net",
                                    "saving",
                                    "repeat",
                                    "skip",
                                    "harm",
                                ],
                                v,
                            )
                        ),
                    )
                )
write("results.csv", rows)

write("clusters.csv", clusters)
