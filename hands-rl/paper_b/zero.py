"""No refit. Match the nominal test seeds and starts under new dynamics."""

import torch as t
import train as tr
from pathlib import Path
from analyze import np, pd, locked, inference


def run():
    rows = []
    for task in tr.TASKS:
        z = t.tensor(np.load(f"test/{task}.npy"), device="cuda")
        panel = tr.random_panel(task, range(3100, 3124), 128, 512, 1)
        for j, algo in enumerate(tr.ALG):
            choice = locked().query("task==@task and algo==@algo").iloc[0]
            w = z[
                j : j + 1,
                :,
                [tr.ARMS.index(choice.fixed), tr.ARMS.index(choice.dynamic)],
            ]
            vals = tr.rollout(task, w, panel, True, False)[0].mean(-1).cpu().numpy()
            for i, (f, d) in enumerate(vals):
                rows.append(
                    dict(
                        task=task,
                        algo=algo,
                        seed=3100 + i,
                        fixed=f,
                        dynamic=d,
                        delta=d - f,
                    )
                )
    df = pd.DataFrame(rows)
    df.to_csv("zero.csv", index=False)
    print(inference(df.groupby("seed").delta.mean()))


if __name__ == "__main__":
    run()
