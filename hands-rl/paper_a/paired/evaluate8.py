import sys
from pathlib import Path
from learn import t, np, json, R, lib, fit, save, load, actions, simulate

sys.path.insert(0, str(Path("../frontier").resolve()))
import train


def sample(library, n, s, d, l):
    z = simulate(library, n, s, l * 0.14, d * 4)
    z["lag"] = t.full_like(z["method"], d)
    if d:
        assert t.equal(*z["f1"].unbind())
    if d == 3:
        assert t.equal(z["y"][:, :2], z["y"][:, 2:4]) and t.equal(
            z["y"][:, 4:6], z["y"][:, 6:]
        )
    return z


def menus(z):
    return actions(net, z, c), 2 * train.plans(old, z, cc)


@t.no_grad()
def evaluate():
    counts = np.zeros((3, 64, 4, 2, 4, 10, 16))
    for d, l in np.ndindex(4, 2):
        for k in range(64):
            seed = 3800000 + 5000 * d + 1000 * l + k
            t.manual_seed(seed)
            pick = t.randint(360, (65536,))
            z = sample(tuple(x[pick] for x in bank), 1, seed + 200, d, l)
            a, b = menus(z)
            ix = t.arange(len(a))
            g = z["method"] * 2 + z["hit"].long()
            for j, (acts, ref) in enumerate(
                [(b.T, 4), (a[:, :4].T, 4), (a[:, :4].T, a[:, 4])]
            ):
                ds = z["ok"][ix, acts] - z["ok"][ix, ref]
                dy = z["y"][ix, acts].double() - z["y"][ix, ref]
                netgain = dy + 0.01 * ((acts < 2).double() - (acts >= 6).double())
                vals = t.stack(
                    [netgain, *[(-dy - e).relu() for e in [0, 0.02, 0.05, 0.1]]], 2
                )
                bits = t.stack(
                    [
                        t.ones_like(acts),
                        ds < 0,
                        ds > 0,
                        acts >= 6,
                        acts < 2,
                        acts != ref,
                    ],
                    2,
                )
                cols = t.cat([bits, vals, vals.square()], 2)
                counts[j, k, d, l] = (
                    t.zeros(4, 10, 16, dtype=t.float64)
                    .index_add_(1, g, cols)
                    .cpu()
                    .numpy()
                )
        print(d, l, flush=True)
        seed = 3890000 + 100 * d + l
        z = sample(bank, 512, seed, d, l)
        ground = train.simulate(bank, 512, seed, l * 0.14, d * 4)
        assert t.equal(ground["y"], z["y"][:, ::2])
        r = {
            k: z[k].cpu().numpy() for k in ("method", "hit", "task", "event", "ok", "y")
        }
        a, b = menus(z)
        r.update(
            new=a.cpu().numpy().astype("uint8"), prev=b.cpu().numpy().astype("uint8")
        )
        for name, (model, cfg) in refits.items():
            r[name] = actions(model, z, cfg)[:, 0].cpu().numpy().astype("uint8")
        np.savez_compressed(R / f"panel{d}{l}.npz", **r)
    np.save(R / "counts.npy", counts)


if __name__ == "__main__":
    t.set_default_device("cuda")
    bank = lib("test")
    z = json.load(open("lock.json"))
    c, i = z["config"], z["i"]
    net = load(f"net{i}", c)
    cc = json.load(open("../frontier/runs/fit15.json"))["config"]
    old = train.network(cc)
    with np.load("../frontier/runs/net15.npz") as w:
        old.load_state_dict({k: t.as_tensor(w[k]) for k in old.state_dict()})
    refits = {}
    for name in ["plain", "blind", "single"]:
        cfg = c | {name: True}
        model, tr = fit(f"fit{i}", cfg, i)
        save(name, model, tr)
        refits[name] = (model, cfg)
        print(name, flush=True)
    evaluate()
