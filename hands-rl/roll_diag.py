"""Paired counterfactuals, legacy terminal failures and deterministic command replay."""

import json
import platform
import sys

import mujoco as mj
import numpy as np

import bare
from roll import OUT, Engine


def save(name, data):
    (OUT / (name + ".json")).write_text(json.dumps(data, indent=1) + "\n")


def play(e, sample, actions=None):
    e.reset(sample, error=0.00018)
    for u in np.zeros((20, 3)) if actions is None else actions:
        if e.step(u)[2]:
            break
    return dict(sample=sample, **e.result)


def ablate(name):
    opts = {
        "mount": {"shift": np.zeros(3)},
        "feed": {"feed": 0},
        "gain": {"gain": 4.5},
        "brake": {"brake": 1},
        "pose_only": {"feed": 0, "gain": 4.5},
    }
    e = Engine(**opts[name])
    save(name, [play(e, i) for i in range(190000, 190048)])


def tail(e):
    x = e.x[-100:]
    k = np.linalg.norm(x[:, 23:26], axis=1).argmax()
    return dict(
        **e.result,
        peak_ms=int(k + 1) * 2 + 7920,
        forces=x[k, 29:32].tolist(),
        force_span=np.ptp(x[:, 29:32], axis=0).tolist(),
        last_mm_s=float(np.linalg.norm(x[-1, 23:26]) * 1000),
    )


def legacy():
    import torch
    from stable_baselines3 import PPO

    torch.set_num_threads(1)
    e = bare.Engine()
    rows = []
    for seed in (11, 22, 33):
        model = PPO.load(bare.OUT / f"ppo_{seed}.zip", device="cpu")
        for r in json.loads((bare.OUT / f"ppo_{seed}_sensor.json").read_text()):
            if r["ok"]:
                continue
            sample = r["sample"]
            s = e.reset(sample, error=0.00018)
            actions = []
            e.brake_steps = 32
            for _ in range(20):
                act = model.predict(s, deterministic=True)[0]
                actions.append(act)
                s, _, done = e.step(act)
                if done:
                    break
            row = {
                "seed": seed,
                "sample": sample,
                "original": tail(e),
                "delta": abs(r["spin"] - e.result["spin"]),
            }
            for n in (1, 64):
                e.brake_steps = n
                play(e, sample, actions)
                row[str(n)] = tail(e)
            rows.append(row)
    save("legacy", rows)


class Recorder(bare.Engine):
    def advance(self, path, pinch=None):
        if self.i == 0:
            self.initial = self.d.qpos.copy()
            if hasattr(self, "source"):
                self.d.qpos[:] = self.source["initial"]
                mj.mj_forward(self.m, self.d)
                self.fixed = self.source["command"]
        super().advance(path, pinch)


def export():
    e = Recorder()
    play(e, 190000)
    mj.mj_saveModel(e.m, str(OUT / "reference.mjb"), None)
    np.savez_compressed(
        OUT / "reference.npz",
        initial=e.initial,
        command=e.command,
        x=e.x,
        pre=e.pre,
        shifts=e.shifts,
    )


def replica(i):
    global shared
    if shared is None:
        shared = Engine()
    rows = json.loads((OUT / "ppo_11_sensor.json").read_text())
    return [play(shared, 190000 + i), play(shared, 190000 + i, rows[i]["actions"])]


shared = None


def platform_test():
    ref = np.load(OUT / "reference.npz")
    rows = {
        "system": platform.system(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "mujoco": mj.__version__,
    }
    for mode in ("native", "command", "compiled"):
        e = Recorder()
        if mode != "native":
            e.source = ref
            e.pre = ref["pre"]
            e.shifts = ref["shifts"]
        if mode == "compiled":
            e.m = mj.MjModel.from_binary_path(str(OUT / "reference.mjb"))
            e.d = mj.MjData(e.m)
        r = play(e, 190000)
        dx = np.max(abs(e.x[: e.i, :23] - ref["x"][: e.i, :23]), axis=1)
        rows[mode] = dict(
            **r,
            first_delta=[
                int(np.argmax(dx > tol) + 1) if (dx > tol).any() else None
                for tol in (0, 1e-10, 1e-5)
            ],
            max_delta=float(dx.max()),
        )
    save(platform.system(), rows)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    arg = sys.argv[1]
    if arg == "legacy":
        legacy()
    elif arg == "export":
        export()
    elif arg == "platform":
        platform_test()
    elif arg == "replica":
        from multiprocessing import Pool

        with Pool(3) as pool:
            save(platform.system() + "_replica", pool.map(replica, range(48)))
    else:
        ablate(arg)
