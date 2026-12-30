from analyze import np, R, ci, write, json

a = [dict(np.load(R / f"confirm{i}.npz")) for i in range(24)]
b = [dict(np.load(R / f"factor{i}.npz")) for i in range(24)]


def metric(group, k):
    return (
        np.array([z[k + "_metrics"][:, 0] for z in group], float).reshape(24, 3, 3)
        * 100
    )


rows = []
for k in ("replay", "low", "weighted", "rich", "pure", "weighted_base"):
    x = metric(b, k)
    y = metric(a, "ridge")
    for j in range(-1, 3):
        v = (x - y).mean((1, 2)) if j < 0 else (x - y)[:, j].mean(1)
        rows.append(dict(arm=k, family=["ppo", "a2c", "trpo", "all"][j], **ci(v)))
        if j < 0:
            print(k, np.round([v.mean(), v.min(), v.max()], 5))
print("replay", np.max(abs(metric(b, "replay") - metric(a, "adaptive"))))
write("factor", rows)
rows = []
for variant in ["geometry", "active"]:
    h = [r for r in map(json.loads, open(R / "orca.jsonl")) if r["variant"] == variant]
    assert len(h) == 36
    rows.append(
        dict(
            rule=variant,
            n=len(h),
            passed=sum(t["ok"] for t in h),
            spin=np.mean([t["spin"] for t in h]),
            best=max(t["spin"] for t in h),
            read=sum(t["second"] for t in h),
            force=sum(t["peak"] >= 6 for t in h),
        )
    )
print(rows)
write("hand", rows)
