import numpy as np
import torch as t
import neural as n


def check():
    t.manual_seed(913)
    dev = n.DEVICE
    # compare analytical diagonal with independent autodiff at a frozen history
    w = t.randn(3, 288, device=dev, dtype=t.float64)
    m = t.randn_like(w) * 0.03
    v = t.rand_like(w) * 0.04
    g = (m / (1 - 0.9**11)).requires_grad_()
    u = n.adam(w, m, v, g, 12, 1.0)[0]
    diag = t.autograd.grad(u.sum(), g)[0]
    scale = (1 - 0.999**12) ** 0.5 / (1 - 0.9**12)
    t.testing.assert_close(n.forecast(m, v, 11) * scale, diag, rtol=1e-9, atol=1e-10)
    x = t.randn(3, 10, 8, device=dev, dtype=w.dtype)
    e = t.randn(3, 10, device=dev, dtype=w.dtype)
    h, mu = n.forward(w.requires_grad_(), x)
    actual = n.scores(w, x, h, e, diag.square())
    for i in range(10):
        s = t.autograd.grad((mu[:, i] * e[:, i] / n.SIG).sum(), w, retain_graph=True)[0]
        t.testing.assert_close(
            actual[:, i], (s * diag).square().sum(1), rtol=1e-9, atol=1e-10
        )
    a, c = n.initialize([19])
    z, e, r = n.simulate("pendulum", a[0], n.panel("pendulum", [19], 1, n.B))
    h, mu = n.forward(a[0], z)
    arm = t.arange(5, device=dev).repeat(2)
    wt, _, _ = n.weighted(*a, z, e, h, arm, 0)
    _, adv = n.critic(c, z, r, wt, 0)
    for j in range(2):
        s = slice(j * 64, (j + 1) * 64)
        rr = r.clone()
        rr[:, s] += 0.4
        other = n.critic(c, z, rr, wt, 0)[1]
        diff = (other - adv).view(10, 128, 64)[:, s]
        t.testing.assert_close(
            diff,
            (0.4 * t.arange(64, 0, -1, device=dev)).expand_as(diff),
            atol=2e-5,
            rtol=1e-5,
        )
    params, _ = n.actor(a, z, e, h, adv, 0)
    for j in range(2):
        s = slice(5 * j, 5 * j + 5)
        p = a[0][s].clone().requires_grad_()
        opt = t.optim.Adam([p], lr=[0.002, 0.006][j], eps=1e-6)
        for k in range([4, 1][j]):
            diff = (n.forward(p, z[s])[1] - mu[s]) / n.SIG
            ratio = (diff * (e[s] - 0.5 * diff)).exp()
            obj = t.minimum(ratio * adv[s], ratio.clamp(0.8, 1.2) * adv[s])
            opt.zero_grad()
            (-obj.mean(1).sum()).backward()
            opt.step()
        t.testing.assert_close(p, params[0][s], rtol=1e-4, atol=2e-5)
    print(
        "Adam Jacobian, projected scores, critic fold isolation and actor updates verified"
    )


def replay():
    for stage, (start, num) in n.STAGES.items():
        d = n.pd.read_csv(n.ROOT / stage / "results.csv")
        for task, part in d.groupby("task"):
            q = n.ROOT / stage
            w = np.load(q / (task + "_actor.npy"))
            log = np.load(q / (task + "_trace.npy"))
            assert log.shape == (128, 2, num, 5, 6) and np.isfinite(log).all()
            for j in range(0, num, 6):
                p = t.tensor(w[:, j : j + 6], device=n.DEVICE).reshape(-1, 288)
                ids = list(range(start + j, start + min(j + 6, num)))
                r = n.evaluate(task, p, ids).cpu().numpy()
                for a, s, k in np.ndindex(*r.shape[:3]):
                    row = part[
                        (part.algo == n.ALG[a])
                        & (part.arm == n.ARMS[k])
                        & (part.seed == ids[s])
                    ]
                    assert len(row) == 1
                    np.testing.assert_allclose(
                        row[["final", "tail"]].values[0], r[a, s, k], atol=1e-6
                    )
        print(stage, len(d), "replayed")


if __name__ == "__main__":
    import sys

    check()
    if "--replay" in sys.argv:
        replay()
