"""Refine shorter sweeps without relaxing the V2 time limit."""

from refine_grip import test, mp, np, folder, json
import sys


def train(n, seed):
    raw = np.array(
        json.loads((folder / "refine.jsonl").read_text().splitlines()[-1])["mean"]
    )
    base = raw[
        {7: [0, 2, 3, 4, 5, 6, 7], 8: list(range(8)), 9: [0, 1, 2, 3, 3, 4, 5, 6, 7]}[n]
    ]
    rng = np.random.default_rng(seed)
    width = np.tile([0.032, 0.019, 0.019, 0.032, 0.019, 0.019], (n, 1))
    mean = base.copy()
    std = width.copy()
    with mp.Pool(5) as pool:
        for gen in range(45):
            candidates = mean + rng.normal(size=(44, n, 6)) * std
            candidates[0] = mean
            horizon = 72 if gen < 30 else 150
            samples = 1 if gen < 30 else 2
            data = pool.map(
                test,
                [
                    (cand, 4200 + gen * 8 + i % 4 + 4 * j, horizon)
                    for i, cand in enumerate(candidates)
                    for j in range(samples)
                ],
            )
            results = np.array(data).reshape(len(candidates), samples, 3).mean(axis=1)
            elite = np.argsort(-results[:, 0])[:7]
            mean = 0.20 * mean + 0.80 * candidates[elite].mean(axis=0)
            std = np.maximum(
                0.11 * width, 0.4 * std + 0.60 * candidates[elite].std(axis=0)
            )
            print(
                json.dumps(
                    dict(
                        gen=gen,
                        deg=results[elite[0], 1],
                        mean=mean.tolist(),
                        best=candidates[elite[0]].tolist(),
                    )
                ),
                flush=True,
            )
        if __debug__:
            val = pool.map(test, [(mean, k, 150) for k in range(7000, 7032)])
            print(json.dumps(dict(validation=val)), flush=True)


def select():
    candidates = []
    for n in (7, 8, 9):
        rows = list(
            map(json.loads, (folder / f"tune{n}.jsonl").read_text().splitlines())
        )
        v = np.array(rows[-1]["validation"])
        candidates.append((v[:, 2].sum(), v[:, 0].mean(), rows[-2]["mean"]))
    (folder / "strict").mkdir(exist_ok=True)
    (folder / "strict/prior.json").write_text(json.dumps(max(candidates)[2]))


if __name__ == "__main__":
    if sys.argv[1] == "select":
        select()
        sys.exit()
    n = int(sys.argv[1])
    train(n, 270 + n)
