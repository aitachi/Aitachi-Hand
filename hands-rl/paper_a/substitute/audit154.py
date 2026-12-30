from analyze import R, np, json, csv, Path


def data(name):
    return list(csv.DictReader(open(name + ".csv")))


records = []
for i in range(1, 21):
    z = json.load(open(R / f"r{i}.json"))
    assert i == z["i"] and (R / f"review{i}.md").exists()
    out = np.load(R / f"r{i}.npz")
    diff = (out["metrics1"] - out["metrics0"]).reshape(3, -1, 5).mean(1) * 100
    np.testing.assert_allclose(diff, z["rows"], atol=1e-5)
    records.append(z)
assert max(records, key=lambda z: z["rank"]) == json.load(open("lock.json"))
first = set()
for i in range(24):
    a = np.load(R / f"confirm{i}.npz")
    b = np.load(R / f"factor{i}.npz")
    first.add(a["adaptive_h"][:, 0].tobytes())
    np.testing.assert_allclose(a["adaptive_metrics"], b["replay_metrics"], atol=1e-6)
    np.testing.assert_allclose(
        a["ridge_metrics"][:, :4], b["pure_metrics"][:, :4], atol=1e-6
    )
    assert np.isfinite(np.load(R / f"sense{i}.npz")["filtered1"]).all()
assert len(first) == 24
assert len(data("grid")) == 125 and len(data("history_grid")) == 408
assert (
    len(data("certificate")) == 24
    and sum(int(r["accept"]) for r in data("certificate")) == 0
)
assert len(data("neural")) == len(data("longer")) == 45
assert len(data("gym")) == 120 and len(list(R.glob("gym*.json"))) == 240
assert len(list(open(R / "orca.jsonl"))) == 72
for d, n in [("longer", 90), ("neural", 600)]:
    paths = list(Path(d).glob("*/*/*.json"))
    assert len(paths) == n
    for path in paths:
        z = json.load(open(path))
        assert 0 <= z["eval_success"] <= 1 and np.isfinite(z["eval_return"])
        assert z["total_steps"] >= (
            65536
            if d == "neural"
            else {
                "nav": 400000,
                "hopper": 600000,
                "grasp": 500000,
                "graspseq": 800000,
                "walker": 600000,
            }[z["env"]]
        )
print("A154 checks passed")
