"""Cross Walker training and evaluation hosts using numeric actor weights."""

import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import prior_full as p

ROOT = Path(__file__).resolve().parent / "cross143"


def run(k):
    seed, tag = k
    label = f"{seed}_{tag}"
    p.ROOT = ROOT / tag
    p.train.BASE["sac_tr_delta"] = 0.001 if tag == "tight" else 0.01
    old = p.evaluate

    def save(t, model, s, device):
        np.savez(
            ROOT / f"{label}.npz",
            **{
                n: v.detach().cpu().numpy()
                for n, v in model.policy_net.state_dict().items()
            },
        )
        return old(t, model, s, device)

    p.evaluate = save
    p.job(("walker", "sac_tr", seed, 8192, "cpu"))
    stats = json.loads(
        (p.ROOT / "8192/raw/walker" / f"sac_tr_dense_s{seed}.json").read_text()
    )["last_train_metrics"]
    assert stats["tr_max_accepted"] <= p.train.BASE["sac_tr_delta"]
    return [label, stats]


if __name__ == "__main__":
    jobs = [(s, t) for s in (2211, 2212, 2311, 2312) for t in ("tight", "default")]
    if sys.argv[1] == "train":
        ROOT.mkdir(exist_ok=True)
        with Pool(3, maxtasksperchild=1) as pool:
            meta = pool.map(run, jobs, chunksize=1)
        (ROOT / "stats.json").write_text(json.dumps(meta, allow_nan=False))
    else:
        p.torch.set_num_threads(1)
        from algos.sac import SAC

        env = p.ENVS["walker"]
        model = SAC(env.obs_dim, env.act_dim, "cpu", p.train.BASE)
        rows = []
        for s, t in jobs:
            label = f"{s}_{t}"
            native = json.loads(
                (ROOT / t / "8192" / f"walker_sac_tr_{s}.json").read_text()
            )[4][0]
            for host in ("local", "other"):
                folder = ROOT if host == "local" else ROOT / "other"
                with np.load(folder / f"{label}.npz", allow_pickle=False) as w:
                    model.policy_net.load_state_dict(
                        {n: p.torch.from_numpy(w[n]) for n in w}
                    )
                value = p.evaluate("walker", model, s, "cpu")
                if host == "local":
                    assert native == value
                rows.append([label, host, value])
        (ROOT / "eval.json").write_text(json.dumps(rows, allow_nan=False))
