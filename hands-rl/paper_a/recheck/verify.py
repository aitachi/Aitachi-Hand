"""Recheck the lock, all reviews, sufficient counts and independent paired panels."""

import csv
import hashlib
import json
import re
from pathlib import Path

import numpy as np
from scipy.stats import binom


def check():
    R = Path("runs")
    lock = json.loads(Path("lock.json").read_text())
    for filename, expected in lock["hashes"].items():
        p = Path(filename)
        raw = p.read_bytes()
        assert (
            hashlib.sha256(
                raw if p.suffix == ".npz" else raw.replace(b"\r\n", b"\n")
            ).hexdigest()
            == expected
        )
    scores = []
    for i in range(1, 21):
        f = json.loads((R / f"fit{i}.json").read_text())
        assert (R / f"review{i}.md").exists() and len(f["rows"]) == 8
        with np.load(R / f"actor{i}.npz") as a:
            assert a["curve"].shape == (f["config"].get("epochs", 64), 6, 5)
            assert all(np.isfinite(a[k]).all() for k in a.files)
        items = [f["rows"][k] for k in ["all", "ppo", "a2c"]]
        if all(x["succ"] >= 0 and x["net"] > 0 and x["reads"] < 1 for x in items):
            scores.append((items[0]["net"], -i))
    assert -max(scores)[1] == lock["winner"] == 11
    lib = []
    for j in range(1, 25):
        d = np.load(R / f"test{j}.npz")
        assert (d["seed"] == 9000 + j).all() and d["kl"].max() <= 0.010001
        lib.extend(d["w"])
    assert len(np.unique(lib, axis=0)) == 360
    counts = np.load(R / "counts.npy")
    assert counts.shape == (48, 10, 3) and np.all(counts.sum((1, 2)) == 65536)
    allow = []
    for i, (row, cell) in enumerate(
        zip(
            csv.DictReader(Path("calibration.csv").read_text().splitlines()),
            counts.sum(0),
            strict=True,
        )
    ):
        n, h, r = map(int, [row["n"], row["harm"], row["rescue"]])
        assert (n, h, r) == (sum(cell), cell[0], cell[2])
        U, L = float(row["upper"]), float(row["lower"])
        assert (
            abs(binom.cdf(h, n, U) - 0.0025) < 1e-9
            and abs(binom.sf(r - 1, n, L) - 0.0025) < 1e-9
        )
        assert int(row["allow"]) == int(U <= L)
        allow.append(U <= L)
    for panel in ["full", "unchanged"]:
        d = dict(np.load(R / (panel + ".npz")))
        assert np.array_equal(np.repeat(np.arange(9001, 9025), 15360), d["seed"])
        expected = np.where(
            np.array(allow)[2 * d["method"] + d["hit"].astype(int)], d["candidate"], 2
        )
        assert np.array_equal(expected, d["screened"])
        assert d["y"].shape == (368640, 4)
        assert np.array_equal(d["ok"], d["y"] > np.exp(-0.04 / 0.06))
    print(
        "Locked fit 11, 20 reviews, 360 motors, 10 paired limits and disjoint panels verified"
    )
    counts2 = np.load(R / "robust_counts.npy").sum(axis=2).reshape(-1, 5)
    data = list(csv.DictReader(Path("joint_bounds.csv").read_text().splitlines()))
    assert len(data) == 80 and counts2[:, 0].sum() == 25165824
    from scipy.stats import beta

    for r, c in zip(data, counts2, strict=True):
        assert [int(r[k]) for k in ("n", "loss", "rescue", "both", "none")] == list(c)
        n, h, b, t, z = c

        def lower(i, n=n):
            return beta.ppf(0.05 / 320, i, n - i + 1) if i else 0.0

        assert abs(lower(b) + lower(n - h) - 1 - float(r["success_floor"])) < 1e-10
        assert abs(lower(z) + lower(n - t) - 1 - float(r["saving_floor"])) < 1e-10
    print("80 joint cells checked")
    if Path("SHA256SUMS").exists():
        lines = Path("SHA256SUMS").read_text().splitlines()
        for line in lines:
            expected, name = line.split("  ", 1)
            p = Path(name)
            raw = p.read_bytes()
            if p.suffix in (".md", ".jsonl", ".csv", ".py", ".json"):
                raw = raw.replace(b"\r\n", b"\n")
            assert hashlib.sha256(raw).hexdigest() == expected, name
        for p in [*Path(".").glob("*.md"), *R.glob("*.md")]:
            for target in re.findall(r"\]\(([^)]+)\)", p.read_text(encoding="utf8")):
                assert target.startswith("https://") or (p.parent / target).exists(), (
                    target
                )
        print(len(lines), "checksums and local links verified")


if __name__ == "__main__":
    check()
