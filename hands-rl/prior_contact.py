from strict_four import Task, BASE, OUT, rollout
import json
import numpy as np
import multiprocessing as mp

task = None


def trial(job):
    global task
    if task is None:
        task = Task()
    task.base, seed = job
    result = rollout(task, seed, lambda _: np.zeros(6))
    return task.total, result["ok"]


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    rng = np.random.default_rng(285)
    mean = BASE.copy()
    scale = np.r_[0.0, 0.0, np.tile([0.017, 0.009, 0.012], 24)]
    candidates = [mean]
    with mp.Pool(14) as pool:
        for i in range(16):
            pop = mean + rng.normal(size=(28, len(mean))) * scale
            pop[0] = mean
            results = (
                np.array(
                    pool.map(
                        trial,
                        [(p, 7000 + i * 2 + j) for p in pop for j in range(2)],
                        chunksize=1,
                    )
                )
                .reshape(28, 2, 2)
                .mean(1)
            )
            best = pop[results[:, 0].argsort()[-6:]]
            mean = 0.25 * mean + 0.75 * best.mean(0)
            scale = np.maximum(scale * 0.88, 0.35 * scale + 0.65 * best.std(0))
            candidates.extend([mean, best[-1]])
            print(i, results[:, 1].mean(), flush=True)
        scores = (
            np.array(
                pool.map(
                    trial,
                    [(p, j) for p in candidates for j in range(7200, 7216)],
                    chunksize=1,
                )
            )
            .reshape(len(candidates), 16, 2)
            .mean(1)
        )
        idx = max(range(len(scores)), key=lambda i: tuple(scores[i, ::-1]))
        print(idx, scores[idx], flush=True)
        (OUT / "prior.json").write_text(
            json.dumps(
                dict(params=candidates[idx].tolist(), index=idx, scores=scores.tolist())
            )
        )
