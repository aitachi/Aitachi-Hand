"""Tune the release trajectory on independent development starts."""

import multiprocessing as mp
from train_contact import prior, Task, rollout, OUT, np, json

task = None


def trial(job):
    global task
    if task is None:
        task = Task(prior())
    candidate, seed = job
    task.brakes = [candidate] * 8
    r = rollout(task, seed, lambda _: np.zeros(6))
    return r["brake"], r["ok"], r["steps"], r["lost"]


if __name__ == "__main__":
    candidates = [[0, 0.19, 0, 0]] + [
        [mode, cut, delay, 0.03]
        for mode in range(4)
        for cut in (0.08, 0.16, 0.25)
        for delay in (0, 2, -2)
    ]
    with mp.Pool(14) as pool:
        results = pool.map(
            trial, [(p, i) for p in candidates for i in range(7700, 7732)], chunksize=1
        )
    batches = [results[i : i + 32] for i in range(0, len(results), 32)]

    def metric(batch):
        return [
            sum(t[1] for t in batch),
            -sum(t[3] > 0 for t in batch),
            -sum(t[2] for t in batch if t[1]),
        ]

    ranking = [metric(b) for b in batches]
    global_best = max(range(len(candidates)), key=ranking.__getitem__)
    print(global_best, ranking[0], ranking[global_best])
    brakes = []
    for phase in range(8):
        by_phase = [
            [t for t in b if t[0] is not None and t[0] % 8 == phase] for b in batches
        ]
        best = (
            max(range(len(candidates)), key=lambda i: (metric(by_phase[i]), ranking[i]))
            if len(by_phase[0]) >= 3
            else global_best
        )
        print(phase, len(by_phase[0]), best, candidates[best])
        brakes.append(candidates[best])
    (OUT / "brakes.json").write_text(
        json.dumps(dict(brakes=brakes, candidates=candidates, ranking=ranking))
    )
