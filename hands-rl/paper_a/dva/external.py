import json, csv, sys
from pathlib import Path
import torch as t, numpy as np
from factor import panel, sub, enrich, metrics, outcomes

t.set_default_device("cpu")
t.set_num_threads(1)
cfg = json.load(open("lock.json"))["cfg"]
root = Path("../regret")


def dataset(paths, deep):
    data = []
    for p in paths:
        z = np.load(p)["cases"]
        if deep:
            z = z[:, 1:]
            seed = int(p.stem.split("_")[-1]) - 38100
            rng = np.random.default_rng(
                (978000 if p.name.startswith("fresh") else 701000) + seed * 100
            )
            prob = rng.uniform(0.15, 0.85, 64)
            rng.uniform(-0.35, 0.35, 64)
            jump = rng.random(64) < prob
            assert np.allclose(z[:, 0, 2], prob)
            z = np.stack(
                [
                    z[:, :, 0] / 1000,
                    z[:, :, 1] >= 1000,
                    z[:, :, 2],
                    z[:, :, 3] / 4,
                    z[:, :, 4],
                    z[:, :, 5],
                    z[:, :, 6],
                    np.broadcast_to(jump[:, None], (64, 4)),
                    z[:, :, 1],
                ],
                2,
            )
        assert (
            np.isfinite(z).all()
            and np.allclose(z[:, :, 5], z[:, :1, 5])
            and np.allclose(z[:, ::2, 6], z[:, 1::2, 6])
        )
        data.append(z)
    a = t.tensor(np.concatenate(data), dtype=t.float32)
    b = a[:, 0]
    x = t.stack([b[:, 4], t.log1p(abs(b[:, 5]))], 1)
    h = t.cat([x[:, None, :].expand(-1, 2, -1), t.log1p(abs(a[:, ::2, 6:7]))], 2)
    labels = t.stack([b[:, 2], b[:, 7], 1 - b[:, 7]], 1)
    return (
        x,
        h,
        a[:, :, 0],
        a[:, :, 1],
        b[:, 3] / 6,
        t.arange(len(b)),
        a[:, :, 8] if deep else b[:, 8],
        labels,
    )


def score(bs):
    a, b = enrich(bs)
    rows = []
    for j in range(2):

        def part(z):
            return [sub(v, v[4] == j / 3) for v in z]

        raw = part(a)
        q, g = panel(raw, part(b), cfg, True)
        rows.append((metrics(outcomes(raw[-1], q).double()).numpy(), g.numpy()))
    return rows


def emit(f, fields):
    w = csv.writer(f, lineterminator="\n")
    w.writerow((fields + " delay mask net success reads tail accepted").split())
    return w


def dump(w, ident, blocks):
    for j, (values, yes) in enumerate(blocks):
        for k, v in enumerate(values):
            w.writerow(
                [
                    *ident,
                    j,
                    k,
                    *[float(x) for x in v],
                    int(yes[k // 2]) if k < 16 and k % 2 else -1,
                ]
            )


def fetch():
    with open("reach.csv", "w", newline="") as f:
        w = emit(f, "scheme seed")

        def src(ids):
            return dataset(
                [
                    Path(f"../expiry/{task}_{i}.npz")
                    for task in ["walker", "hopper", "ant", "inner"]
                    for i in ids
                ],
                False,
            )

        tr = src(range(6))
        va = src([6, 7])
        for mode in ["source", "target"]:
            cal = (
                src([8, 9])
                if mode == "source"
                else dataset(
                    [Path(f"../expiry/fetch_{i}.npz") for i in range(10)], False
                )
            )
            for i in range(20, 40):
                te = dataset([root / f"fetch_{i}.npz"], False)
                dump(w, [mode, i], score([tr, va, cal, te]))


def deep():
    tasks = ["walker", "hopper", "ant"]
    records = []
    with open("external.csv", "w", newline="") as f:
        w = emit(f, "motor task algo seed panel")
        for motor in ["base", "dva"]:
            for task in tasks:
                for alg in ["ppo", "td3", "sac"]:

                    def path(e, i, fresh=False):
                        prefix = "fresh_" if fresh else ""
                        folder = (
                            Path("runs")
                            if motor == "dva"
                            else root / ("fresh" if fresh else "deep")
                        )
                        return folder / f"{prefix}{e}_{alg}_{38100 + i}.npz"

                    for i in range(3):
                        z = np.load(path(task, i))
                        assert z["steps"] >= 600000
                        if motor == "dva":
                            assert z["loss_calls"] > 0 and np.isfinite(z["trace"]).all()

                        def source(j):
                            return dataset(
                                [path(e, j % 3) for e in tasks if e != task], True
                            )

                        tr = source(i + 1)
                        mix = source(i + 2)
                        mask = (t.arange(len(mix[0])) % 4) < 2
                        va, cal = sub(mix, mask), sub(mix, ~mask)
                        for fresh in [False, True]:
                            p = path(task, i, fresh)
                            te = dataset([p], True)
                            a = np.load(p)["cases"]
                            ident = [motor, task, alg, i, int(fresh)]
                            records.append(
                                [
                                    *ident,
                                    int(z["steps"]),
                                    int(z["updates"]),
                                    float(z["seconds"]),
                                    int(z["loss_calls"]) if motor == "dva" else 0,
                                    a[:, 0, 0].mean(),
                                    a[:, 0, 1].mean(),
                                ]
                            )
                            dump(w, ident, score([tr, va, cal, te]))
                    print(motor, task, alg, flush=True)
    with open("motors.csv", "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(
            "motor task algo seed panel steps updates seconds calls clean_return length".split()
        )
        w.writerows(records)


if __name__ == "__main__":
    if "fetch" in sys.argv:
        fetch()
    if "deep" in sys.argv:
        deep()
