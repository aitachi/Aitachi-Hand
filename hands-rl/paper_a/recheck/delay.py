"""Sensitivity to equal delivery delay. The 12-step arm suppresses expired orders."""

from agent import act, load
from evaluation import locked, motors
from world import R, init, mean, np, step, t


@t.no_grad()
def simulate(lib, n, seed, shock=0.14, delay=0):
    t.manual_seed(seed)
    task, method, w = lib
    x, v, k = init(task, n)
    a = 0.64 * t.rand_like(x) - 0.32
    m = a + 0.05 * t.randn_like(x)
    peak = t.zeros_like(x)
    for j in range(16):
        x, v, load = step(x, v, mean(w, x, v) + a - m, k, j)
        peak = t.maximum(peak, abs(load + 0.08 * t.randn_like(x)))
    b = (t.where(t.rand_like(x) < 0.45, -a, a) + 0.07 * t.randn_like(x)).clip(-0.4, 0.4)
    z = b + 0.18 * t.randn_like(x)
    pilot = (0.55 * z).clip(-0.4, 0.4)
    first = (b + 0.045 * t.randn_like(x)).clip(-0.4, 0.4)
    after = (b + (k[-1] == 18) * shock * t.randn_like(x)).clip(-0.4, 0.4)
    second = (after + 0.045 * t.randn_like(x)).clip(-0.4, 0.4)
    hit = peak > 0.4
    tau = 0.05**2 + 0.07**2
    K = tau / (tau + 0.18**2)
    s = t.tanh(m * z / (tau + 0.18**2) + 0.5 * np.log(0.55 / 0.45))
    residual = K * z + (1 - K) * m * s - pilot
    sig = (K * 0.18**2 + (1 - K) ** 2 * m * m * (1 - s * s) + residual**2).sqrt()
    E = x * x + 0.18 * v * v
    f0 = t.stack(
        [
            abs(m) * 4,
            abs(z) * 3,
            abs(residual) * 12,
            sig * 8,
            abs(x) * 5,
            abs(v) * 2,
            t.log1p(peak),
            x * residual * 50,
            v * residual * 20,
            t.exp(-E / 0.06),
            -w[:, 0, None].expand_as(x) / 3,
        ],
        -1,
    )
    X = x.expand(2, -1, -1)
    V = v.expand_as(X)
    ordered = t.stack([pilot, first])
    corr = ordered if not delay else pilot.expand_as(ordered)
    err = []
    for j in range(4):
        if j >= delay:
            corr = ordered
        u = mean(w, X, V)
        xn, vn, L = step(X, V, u + (b if j < 2 else after) - corr, k, 16 + j)
        err.append(
            (
                (vn - V) / 0.08
                + 0.4 * V
                + 0.7 * X
                + L
                + 0.08 * (t.randn_like(L[:1]) if delay else t.randn_like(L))
            )
            / 3
            - u
        )
        X, V = xn, vn
    e = (err[2] + err[3]) / 2
    pre = (err[0] + err[1]) / 2
    shift = e - pre
    Y = X * X + 0.18 * V * V
    extra = t.stack(
        [
            abs(e) * 10,
            abs(pre) * 10,
            abs(shift) * 10,
            abs(X) * 6,
            abs(V) * 3,
            e * X * 50,
            e * V * 20,
            t.exp(-Y / 0.06),
            abs(corr - z) * 5,
            abs(e + shift) * 6,
            abs(e) * t.exp(-Y / 0.06) * 10,
        ],
        -1,
    )
    f1 = t.cat([f0.expand(2, -1, -1, -1), extra], -1)
    X = X.repeat_interleave(2, 0)
    V = V.repeat_interleave(2, 0)
    corrections = t.stack([pilot, second, first, second])
    for j in range(4, 16):
        applied = (
            corrections
            if j >= 4 + delay
            else ordered.repeat_interleave(2, 0)
            if j >= delay
            else pilot
        )
        X, V, _ = step(X, V, mean(w, X, V) + after - applied, k, j + 16)
    energy = X.square() + 0.18 * V.square()
    return {
        "f0": f0.reshape(-1, 11).clip(-5, 5),
        "f1": f1.reshape(2, -1, 22).clip(-5, 5),
        "method": method.repeat_interleave(n),
        "event": k[-1].flatten(),
        "hit": hit.flatten(),
        "ok": (energy < 0.04).float().reshape(4, -1).T,
        "y": t.exp(-energy / 0.06).reshape(4, -1).T,
        "task": task.repeat_interleave(n),
    }


if __name__ == "__main__":
    t.set_default_device("cuda")
    models, c = load(locked())
    lib = motors()
    for shock in (0.14, 0):
        for delay in (0, 4, 8, 12):
            d = simulate(lib, 384, 1550910, shock, delay)
            if delay:
                assert t.equal(d["f1"][0], d["f1"][1])
            a = act(models, d, c)
            if delay == 12:
                assert t.equal(d["y"][:, 0], d["y"][:, 1]) and t.equal(
                    d["y"][:, 2], d["y"][:, 3]
                )
                a = a // 2 * 2
            np.savez_compressed(
                R / f"lag{int(shock > 0)}_{delay}.npz",
                candidate=a.cpu().numpy().astype(np.uint8),
                **{
                    k: d[k].cpu().numpy()
                    for k in ["ok", "y", "method", "event", "hit", "task"]
                },
            )
