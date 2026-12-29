"""Secondary timing control. Both windows have a full correction channel."""

import sys
from pathlib import Path

import numpy as np
import torch
from fit import tasks
from score import GaussianActor, panel
from stage import reset


@torch.no_grad()
def run(path):
    task, _, s = path.stem.split("_")
    seed = int(s)
    env, x = reset(task, 10000 * tasks.index(task) + seed, 128, 13, "cpu")
    model = GaussianActor(env.obs_dim, env.act_dim)
    with np.load(path, allow_pickle=False) as w:
        model.load_state_dict({k: torch.from_numpy(w[k]) for k in model.state_dict()})
    _, eps = panel(seed, task, env.act_dim)
    live = torch.ones(13 * 128, dtype=torch.bool)
    wins = torch.zeros_like(live)
    length = torch.zeros_like(live, dtype=torch.long)
    for step in range(env.max_steps):
        act = torch.cat([model.act(xx, deterministic=True)[0] for xx in x.split(128)])
        if step < 16:
            # prior both windows, exact then prior, prior then exact, exact both
            prior = eps[step, :128]
            exact = torch.zeros_like(prior)
            r = torch.cat(
                [
                    prior,
                    exact if step < 8 else prior,
                    prior if step < 8 else exact,
                    exact,
                ]
            )
            act = (act + torch.cat([r, eps[step, 512:]])).clamp(-1, 1)
        if step < 8:
            p, e, l, b = act[:512].chunk(4)
            assert torch.equal(p[live[:128]], l[live[:128]]) and torch.equal(
                e[live[128:256]], b[live[128:256]]
            )
        x, _, done, info = env.step(act)
        wins |= done & live & info["episode_success"].bool()
        length += live
        live &= ~done
        if not live.any():
            break
    assert not live.any()
    w = wins.numpy()[:512].reshape(4, 128)
    h = length.numpy()[:512].reshape(4, 128)
    with np.load(path.parent.parent / "out" / path.name) as ref:
        assert np.array_equal(w[[0, 3]], ref["y"][[0, 3]])
        assert np.array_equal(h[[0, 3]], ref["length"][[0, 3]])
    np.savez_compressed(Path("window") / path.name, y=w, length=h)
    print(path, flush=True)


if __name__ == "__main__":
    torch.set_num_threads(1)
    Path("window").mkdir(exist_ok=True)
    for folder in (Path("actors"), Path("fresh/actors")):
        for path in sorted(folder.glob("*_ppo_3[12]*.npz")):
            if (
                int(path.stem.split("_")[-1]) % 5 == int(sys.argv[1])
                and not (Path("window") / path.name).exists()
            ):
                run(path)
