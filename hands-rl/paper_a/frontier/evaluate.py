"""Fresh calibration streams and paired evaluation of the locked policy."""

import json

from inference import GRID, certify
from lock import verify
from motors_new import load
from train import R, decide, fit, network, np, plans, simulate, t


def restore(i):
    c = json.loads((R / f"fit{i}.json").read_text())["config"]
    model = network(c)
    with np.load(R / f"net{i}.npz") as f:
        model.load_state_dict({k: t.as_tensor(f[k]) for k in model.state_dict()})
    return model, c


def sample(lib, n, seed, d, l):
    z = simulate(lib, n, seed, l * 0.14, d * 4)
    z["lag"] = t.full_like(z["method"], d)
    if d:
        assert t.equal(*z["f1"].unbind(0))
    if d == 3:
        assert t.equal(z["y"][:, ::2], z["y"][:, 1::2])
    return z


@t.no_grad()
def calibrate(lib, model, c):
    counts = np.zeros((64, 4, 2, 4, 10, 16))
    for d in range(4):
        for l in range(2):
            for k in range(len(counts)):
                seed = 1380000 + d * 5000 + l * 1000 + k
                t.manual_seed(seed)
                pick = t.randint(360, (65536,))
                z = sample(tuple(x[pick] for x in lib), 1, seed + 200, d, l)
                acts = plans(model, z, c).T
                ix = t.arange(acts.shape[1])
                g = z["method"] * 2 + z["hit"].long()
                ds = z["ok"][ix, acts] - z["ok"][:, 2]
                dy = z["y"][ix, acts].double() - z["y"][:, 2]
                net = dy + 0.01 * ((acts == 0).double() - (acts == 3).double())
                vals = t.stack([net, *[(-dy - e).relu() for e in GRID]], 2)
                b = t.stack(
                    [
                        t.ones_like(acts),
                        ds < 0,
                        ds > 0,
                        acts == 3,
                        acts == 0,
                        acts != 2,
                    ],
                    2,
                )
                cols = t.cat([b, vals, vals.square()], 2)
                counts[k, d, l] = (
                    t.zeros(4, 10, 16, dtype=t.float64)
                    .index_add_(1, g, cols)
                    .cpu()
                    .numpy()
                )
            print("calibrated", d, l, flush=True)
    np.save(R / "counts.npy", counts)
    certify(counts)


def refits(i, c):
    result = {}
    for name, opts in [
        ("timeless", {"blind": True}),
        ("no_tail", {"risk": 0, "dual": 0}),
        ("free", {"price": 0}),
        ("no_error", {"no_error": True}),
        ("no_success", {"success": 0, "harm": 0}),
    ]:
        cfg = c | opts
        net, curve = fit(i, cfg)
        result[name] = (net, cfg)
        np.savez_compressed(
            R / f"{name}.npz",
            curve=curve.cpu().numpy(),
            **{k: v.detach().cpu().numpy() for k, v in net.state_dict().items()},
        )
        print(name, flush=True)
    return result


@t.no_grad()
def panel(lib, methods):
    for d in range(4):
        for l in range(2):
            z = sample(lib, 512, 1430000 + d * 100 + l, d, l)
            result = {
                k: z[k].cpu().numpy()
                for k in ("method", "hit", "task", "ok", "y", "event")
            }
            for name, (net, cfg) in methods.items():
                result[name] = decide(net, z, cfg).cpu().numpy().astype("uint8")
                if name == "raw":
                    result["plans"] = plans(net, z, cfg).cpu().numpy().astype("uint8")
            np.savez_compressed(R / f"paired{d}{l}.npz", **result)


if __name__ == "__main__":
    i = verify()
    t.set_default_device("cuda")
    lib = load()
    model, c = restore(i)
    calibrate(lib, model, c)
    panel(lib, dict(raw=(model, c), **refits(i, c)))
