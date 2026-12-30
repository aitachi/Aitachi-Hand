"""Exploratory post-panel audit with new streams. Fixed equal mixture over seeds, plants and laws."""

from sensing import t, np, gather, route, R
from scipy.special import rel_entr
from analyze import write


def audit(i, shift):
    z = np.load(R / f"sense{i}.npz")
    theta = t.as_tensor(z["late"]), t.as_tensor(z["early"])
    w = t.as_tensor(np.load(R / f"confirm{i}.npz")["adaptive_w"])
    d = gather(i, w, 4096, 6940000 + 10000 * shift, shift)
    a = route(d, theta)
    ix = t.arange(len(a))
    dy = d["y"][ix, a] - d["y"][:, 5]
    ds = d["ok"][ix, a] - d["ok"][:, 5]
    save = (a < 2).float()
    net = dy + 0.01 * save
    assert t.all(a < 6)
    return (
        t.stack(
            [
                ds.relu(),
                (-ds).relu(),
                save,
                net.relu() / 1.01,
                (-net).relu(),
                *((-dy - v).relu() / (1 - v) for v in [0, 0.02, 0.05, 0.10]),
            ]
        )
        .double()
        .reshape(9, 4, 2, 3, -1)
        .sum((2, 4))
        .cpu()
        .numpy()
    )


def endpoint(x, upper):
    a = x if upper else np.zeros_like(x)
    b = np.ones_like(x) if upper else x
    for j in range(65):
        p = (a + b) / 2
        small = n * (rel_entr(x, p) + rel_entr(1 - x, 1 - p)) < np.log(216 / 0.05)
        a, b = np.where(small == upper, p, a), np.where(small == upper, b, p)
    return b if upper else a


if __name__ == "__main__":
    t.set_default_device("cuda")
    n = 24 * 3 * 2 * 4096
    rows = []
    for shift in (0, 1):
        raw = np.stack([audit(i, shift) for i in range(24)])
        np.save(R / f"risk{shift}.npy", raw)
        x = raw.sum(0) / n
        lo = endpoint(x, False)
        hi = endpoint(x, True)
        for d, k in np.ndindex(4, 3):
            lower = lo[:, d, k]
            upper = hi[:, d, k]
            s = lower[0] - upper[1]
            net = 1.01 * lower[3] - upper[4]
            risk = min(
                v + (1 - v) * u / 0.02 for v, u in zip([0, 0.02, 0.05, 0.1], upper[5:])
            )
            rows.append(
                dict(
                    shift=shift,
                    delay=d * 4,
                    algorithm=["ppo", "a2c", "trpo"][k],
                    n=n,
                    success_lower=s,
                    net_lower=net,
                    saving_lower=lower[2],
                    tail_upper=risk,
                    accept=int(s >= 0 and net > 0 and lower[2] > 0 and risk <= 0.15),
                )
            )
    write("certificate", rows)
    print([r for r in rows if r["accept"]])
