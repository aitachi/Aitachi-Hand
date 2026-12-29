"""Fresh calibration streams and paired evaluation of the locked policy."""

import json

from bounds import ETA, certify
from lock import verify
from motors_new import load
from train import ROOT, R, decide, fit, network, np, simulate, t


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
    counts = np.zeros((32, 4, 2, 10, 15))
    for d in range(4):
        for l in range(2):
            for k in range(len(counts)):
                seed = 380000 + d * 5000 + l * 1000 + k
                t.manual_seed(seed)
                pick = t.randint(360, (65536,))
                z = sample(tuple(x[pick] for x in lib), 1, seed + 200, d, l)
                a = decide(model, z, c)
                ix = t.arange(len(a))
                g = z["method"] * 2 + z["hit"].long()
                ds = z["ok"][ix, a] - z["ok"][:, 2]
                dy = z["y"][ix, a].double() - z["y"][:, 2]
                net = dy + 0.01 * (
                    1.0 - a.remainder(2).double() - a.div(2, rounding_mode="floor")
                )
                b = t.stack([t.ones_like(a), ds < 0, ds > 0, a == 3, a == 0], 1)
                v = t.stack([net, *[(-dy - e).relu() for e in ETA]], 1)
                columns = t.cat((b, v, v.square()), 1)
                counts[k, d, l] = (
                    t.zeros(10, 15, dtype=t.float64)
                    .index_add_(0, g, columns)
                    .cpu()
                    .numpy()
                )
            print("calibrated", d, l, flush=True)
    np.save(R / "counts.npy", counts)
    certify(counts.sum(0))


def refits(i, c):
    result = {}
    for name, opts in [
        ("timeless", {"blind": True}),
        ("no_tail", {"risk": 0, "dual": 0}),
        ("free", {"price": 0}),
        ("no_error", {"no_error": True}),
        ("no_success", {"success": 0}),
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
    from agent import act, init

    old = ROOT / "recheck/runs"
    c = json.loads((old / "fit11.json").read_text())["config"]
    nets = init(c)
    with np.load(old / "actor11.npz") as f:
        for i, p in enumerate(p for net in nets for p in net.parameters()):
            p.copy_(t.as_tensor(f[f"p{i}"]))
    for d in range(4):
        for l in range(2):
            z = sample(lib, 512, 430000 + d * 100 + l, d, l)
            result = {
                k: z[k].cpu().numpy()
                for k in ("method", "hit", "task", "ok", "y", "event")
            }
            a = act(nets, z, c)
            result["previous"] = (
                (a if d < 3 else a // 2 * 2).cpu().numpy().astype("uint8")
            )
            for name, (net, cfg) in methods.items():
                result[name] = decide(net, z, cfg).cpu().numpy().astype("uint8")
            np.savez_compressed(R / f"paired{d}{l}.npz", **result)


if __name__ == "__main__":
    i = verify()
    t.set_default_device("cuda")
    lib = load()
    model, c = restore(i)
    calibrate(lib, model, c)
    panel(lib, dict(raw=(model, c), **refits(i, c)))
