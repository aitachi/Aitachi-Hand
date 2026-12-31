"""Check CUDA float32 kernels against Gymnasium recorded one-step outputs."""

import sys, numpy as np

if sys.argv[1] == "reference":
    import gymnasium as gym

    rng = np.random.default_rng(7212)
    samples = {}
    for name in ["Pendulum-v1", "CartPole-v1"]:
        e = gym.make(name).unwrapped
        e.reset(seed=105)
        l = []
        for j in range(2000):
            p = name.startswith("P")
            state = rng.uniform(-1, 1, 2 if p else 4) * (
                [3, 7] if p else [1, 2, 0.18, 2]
            )
            e.reset()
            e.state = state.copy()
            a = rng.uniform(-2, 2) if p else int(j % 2)
            _, r, done, _, _ = e.step(np.array([a]) if p else a)
            l.append([*state, a, *e.state, -r if p else float(done)])
        e.close()
        samples[name] = np.array(l)
    np.savez("r3/reference.npz", **samples)
else:
    import physics, torch as t

    for name, data in np.load("r3/reference.npz").items():
        p = name.startswith("P")
        x = t.tensor(data, dtype=t.float32, device="cuda").T
        if p:
            pred = physics.pendulum(*x[:3], t)
        else:
            step = physics.cart(*x[:5], t)
            pred = (
                *step,
                ((step[0].abs() > 2.4) | (step[2].abs() > 0.20943951)).float(),
            )
        err = np.abs(t.stack(pred).cpu().numpy().T - data[:, 3 if p else 5 :]).max()
        print(name, "CUDA max abs error", err)
        assert err < 1e-5
