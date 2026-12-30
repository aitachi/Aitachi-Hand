import numpy as np, sys, time
from pathlib import Path
from multiprocessing import Pool


def job(key):
    task, seed = key
    dest = Path(f"inner_{seed}.npz")
    if dest.exists():
        return
    rng = np.random.default_rng(253400 + seed)
    start = time.time()
    if task == "orca":
        sys.path.insert(0, "../bound")
        from hand import actor, OUT, make, MATERIALS

        pi = actor(OUT / "joint_44.npz")
        bank = make(28, "hex")
        W = np.zeros((10, 4))
    else:
        import gymnasium as gym, gymnasium_robotics

        gym.register_envs(gymnasium_robotics)
        env = gym.make(
            dict(
                walker="Walker2d-v5",
                hopper="Hopper-v5",
                ant="Ant-v5",
                fetch="FetchReachDense-v4",
            )[task]
        )

        def encode(o):
            if isinstance(o, dict):
                o = np.r_[
                    o["observation"], 10 * (o["desired_goal"] - o["achieved_goal"])
                ]
            return np.r_[np.tanh(o), 1.0]

        W = rng.normal(
            0, 0.04, (len(env.action_space.low), len(encode(env.reset(seed=seed)[0])))
        )
    steps = 0

    def roll(w, key, q=0, train=False):
        nonlocal steps
        g = np.random.default_rng(key)
        d = key % 2 * 2
        p = 0.15 + 0.7 * g.random()
        jump = g.random() < p
        b = g.uniform(-0.35, 0.35)
        after = -b if jump else b
        pilot = b + 0.18 * g.normal()
        history = []
        if task == "orca":
            j = int(g.integers(6))
            jj = (j + 2) % 6 if jump else j

            def adjust(e, h, q0):
                t = e.i
                if t == 120:
                    e.configure(23, *MATERIALS[jj])
                if t in (60, 180):
                    history.append(float(np.mean(e.x[t - 10 : t, 29:32])))
                k = (
                    jj
                    if q % 2 and t >= 180 + 20 * d
                    else j
                    if q >= 2 and t >= 60 + 20 * d
                    else 2
                )
                mu, rho = MATERIALS[k]
                f = np.array(
                    [1, (mu - 1.1) * 10, (rho - 0.002) * 1000, min(1, t / 300)]
                )
                return q0 + 0.012 * np.clip(w @ f, -0.5, 0.5) if t >= 60 else q0

            bank.pool[28].adjust = adjust

            def policy(o):
                x = o.copy()
                x[11:13] = [1, 1]
                return pi(x)

            r = bank.run((28, j, key), 23, policy)
            steps += r["steps"]
            y = float(r["spin"]) / 360
            ok = float(r["ok"])
            pilot = 0
        else:
            o = encode(env.reset(seed=key)[0])
            ret = 0
            for t in range(64 if train else 32):
                history.append(float(np.linalg.norm(o[:-1])))
                est = (
                    after if q % 2 and t >= 2 + d else b if q >= 2 and t >= d else pilot
                )
                u = np.tanh(w @ o)
                u[0] = np.clip(u[0] + (b if t < 1 else after) - est, -1, 1)
                o, r, end, trunc, info = env.step(u)
                o = encode(o)
                ret += r
                steps += 1
                if end or trunc:
                    break
            y = ret / (10 if task == "fetch" else 100)
            ok = float(
                info["is_success"]
                if task == "fetch"
                else len(history) == (64 if train else 32)
            )
        h = (history + [0, 0, 0])[:2]
        return [y, ok, p, d, pilot, h[0], h[1], jump, len(history)]

    trace = []
    for j in range(8 if task == "orca" else 28):
        dirs = rng.normal(size=(2 if task == "orca" else 5, *W.shape))
        key = 100000 + seed * 1000 + j + 1200000
        a = np.array(
            [[roll(W + s * 0.05 * v, key, 0, True)[0] for s in (1, -1)] for v in dirs]
        )
        W += (
            0.018
            * np.einsum("i,ijk->jk", (a[:, 0] - a[:, 1]) / (a.std() + 1e-6), dirs)
            / len(dirs)
        )
        trace.append(a.mean())
    trainsteps = steps
    cases = np.array(
        [
            [roll(W, 300000 + seed * 1000 + i + 1200000, k) for k in range(4)]
            for i in range(36 if task == "orca" else 256)
        ]
    )
    np.savez(
        dest,
        w=W,
        trace=trace,
        cases=cases,
        trainsteps=trainsteps,
        steps=steps,
        seconds=time.time() - start,
    )
    print(task, seed, trainsteps, cases[:, :, 0].mean(), flush=True)


if __name__ == "__main__":
    with Pool(5) as pool:
        pool.map(job, [("orca", i) for i in range(10)])
