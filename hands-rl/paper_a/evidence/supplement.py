from stats import np, json, save, stats, R
from pathlib import Path

a = []
for source in ["headroom", "boundary"]:
    for j, r in enumerate(json.load(open(source + ".json"))):
        for k, d in r.items():
            a.append(
                dict(
                    source=source,
                    plant=6 if source == "headroom" else j // 3,
                    update=[0, 47, 95][j % 3],
                    arm=k,
                    **d,
                    reduction=100 * (1 - d["mse"] / r["fixed"]["mse"]),
                )
            )
save("headroom", a)
a = []
for i in range(30):
    x = np.load(R / f"strong{i}.npz")
    z = np.load(R / f"confirm{i}.npz")
    assert np.array_equal(x["adaptive_metrics"], z["adaptive_metrics"])
    for k in ["pooled", "cross", "upper", "gcv"]:
        a.append(
            dict(
                seed=i,
                control=k,
                diff=100
                * (
                    x["adaptive_metrics"][:, 0].astype(float) - x[k + "_metrics"][:, 0]
                ).mean(),
            )
        )
save("sensitivity", a)
for k in ["pooled", "cross", "upper", "gcv"]:
    print(k, stats([r["diff"] for r in a if r["control"] == k]))
b = []
for arm in ["base", "fixed", "adaptive", "lambda", "gate", "uniform"]:
    for i in range(20):
        p = json.load(open(f"records/{i}_{arm}.json"))
        b.append(
            dict(
                arm=arm,
                seed=i,
                score=p["eval_success"] * 100,
                ret=p["eval_return"],
                gate=np.mean(p["trace"], 0)[0],
                reg=np.mean(p["trace"], 0)[1],
            )
        )
save("walker", b)
values = np.array([x["score"] for x in b]).reshape(6, 20)
for j, v in enumerate(values):
    print(j, v.mean(), stats(v - values[1]))
h = list(map(json.loads, open(R / "early.jsonl")))
save("hand", h)
assert len(h) == 72 and sum(r["second"] for r in h) == 36
