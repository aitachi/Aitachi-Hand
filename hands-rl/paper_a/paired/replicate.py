from learn import R, t, np, json, fit, metrics, actions, lib, make, save
from sys import argv

if __name__ == "__main__":
    t.set_default_device("cuda")
    c = json.load(open("lock.json"))["config"]
    tests = [make(lib("test"), 32, 2500000 + 10000 * i, bool(i)) for i in range(2)]
    for s in map(int, argv[1:]):
        for k in (0, 1, 8):
            net, tr = fit("fit" + str(s), c, 100 + s, k)
            save(f"rep{s}_{k}", net, tr)
            val = [metrics(z, actions(net, z, c)[:, 0]).tolist() for z in tests]
            (R / f"rep{s}_{k}.json").write_text(
                json.dumps(
                    dict(
                        seed=s,
                        draws=k,
                        rows=val,
                        torch=str(t.__version__),
                        device=t.cuda.get_device_name(),
                    )
                )
            )
            print(s, k, round(val[0][0][0], 4), flush=True)
