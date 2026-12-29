"""Six fresh seeds, matched low vs default SAC-TR budget. Isolate every arm; log progress."""

import json
import sys
from multiprocessing import Pool

import prior_full as p


def run(job):
    task, seed, tag, cap, steps = job
    p.ROOT = (
        p.Path(__file__).resolve().parents[1]
        / ("hold137" if steps == p.BUDGET[task] else "pilot137")
        / tag
    )
    p.train.BASE["sac_tr_delta"] = cap
    dest = p.ROOT / str(steps) / f"{task}_sac_tr_{seed}.json"
    old = p.train.make_algo

    def observed(*args):
        p.torch.set_num_threads(1)
        model = old(*args)
        assert model.tr_delta == cap
        update = model.update_if_ready

        def monitored():
            z = update()
            if z and (model.tr_updates == 16 or model.tr_updates % 4096 == 0):
                print(
                    "UPDATE",
                    task,
                    seed,
                    tag,
                    model.tr_updates,
                    model.tr_backtracks,
                    flush=True,
                )
            return z

        model.update_if_ready = monitored
        return model

    p.train.make_algo = observed
    try:
        p.job((task, "sac_tr", seed, steps, "cpu"))
        meta = json.loads(
            (dest.parent / "raw" / task / f"sac_tr_dense_s{seed}.json").read_text()
        )["last_train_metrics"]
        assert meta["tr_max_accepted"] <= cap and meta["tr_updates"] > 0
        print(
            "DONE",
            task,
            seed,
            tag,
            meta["tr_updates"],
            meta["tr_backtracks_total"],
            flush=True,
        )
    finally:
        p.train.make_algo = old


if __name__ == "__main__":
    smoke = sys.argv[1] == "smoke"
    tasks = ["nav"] if smoke else ["nav", "grasp", "hopper", "walker", "graspseq"]
    jobs = [
        (t, s, tag, cap, 4608 if smoke else p.BUDGET[t])
        for s in ([2010] if smoke else list(range(2011, 2017)))
        for t in tasks
        for tag, cap in [("tight", 0.001), ("default", 0.01)]
    ]
    with Pool(1 if smoke else int(sys.argv[1])) as pool:
        pool.map(run, jobs, chunksize=1)
