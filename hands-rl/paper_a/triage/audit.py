"""Independent checks of the prospective split, calibration endpoints and tables."""

import csv
import json
import re
from pathlib import Path

import numpy as np
from scipy.stats import binom

from bounds import EPS, ETA
from lock import R, verify
from report import tail


def read(p):
    return list(csv.DictReader(Path(p).read_text().splitlines()))


def check():
    winner = verify()
    scores = []
    for i in range(1, 21):
        z = json.loads((R / f"fit{i}.json").read_text())
        x = np.array(z["rows"])
        assert x.shape == (4, 5) and np.isfinite(x).all()
        with np.load(R / f"net{i}.npz") as f:
            assert f["curve"].shape == (z["config"]["epochs"], 3, 20)
            assert all(np.isfinite(f[k]).all() for k in f.files)
        scores.append((((x[:, 1] >= 0) & (x[:, 2] > 0)).sum(), x[:, 0].mean(), -i))
    assert -max(scores)[2] == winner == 10
    weights = []
    for j in range(24):
        with np.load(R / f"motor{j}.npz") as f:
            assert (f["seed"] == 9101 + j).all() and f["kl"].max() <= 0.010001
            weights.extend(f["w"])
    assert len(np.unique(weights, axis=0)) == 360
    a = np.load(R / "counts.npy")
    assert a.shape == (32, 4, 2, 10, 15)
    assert (a[..., 0].sum(axis=-1) == 65536).all()
    cells = a.sum(0).reshape(80, 15)
    cards = read("limits.csv")
    for row, z in zip(cards, cells, strict=True):
        n = int(z[0])
        assert [int(row[k]) for k in ("n", "harm", "rescue", "both", "none")] == list(
            z[:5]
        )
        low = binom  # use independent tail inversion at the claimed endpoints
        from scipy.stats import beta

        limits = []
        for k in [z[2], n - z[1], z[4], n - z[3]]:
            value = beta.isf(1 - EPS, k, n + 1 - k) if k else 0.0
            if k:
                assert abs(low.sf(k - 1, n, value) - EPS) < 1e-9
            limits.append(value)
        assert abs(sum(limits[:2]) - 1 - float(row["success"])) < 1e-10
        assert abs(sum(limits[2:]) - 1 - float(row["saving"])) < 1e-10
        q = float(row["weight"])
        assert 0 <= q <= 1
        if q:
            assert min(float(row[k]) for k in ("success", "saving", "gain")) >= 0
        assert float(row["tail"]) <= 0.15000001
        mu = z[5:10] / n
        v = (z[10:] - n * mu**2) / (n - 1)
        h = np.log(2 / EPS)
        r = (2 * np.maximum(v, 0) * h / n) ** 0.5 + np.r_[2.02, 1 - ETA] * (
            7 * h / (3 * n - 3)
        )
        assert abs(float(row["gain"]) - (mu[0] - r[0])) < 1e-10
        assert abs(min(ETA + 50 * q * (mu[1:] + r[1:])) - float(row["tail"])) < 1e-10
    q = np.array([float(x["weight"]) for x in cards]).reshape(4, 2, 10)
    assert np.array_equal(q[:, 0], q[:, 1])
    for d in range(4):
        for l in range(2):
            with np.load(R / f"paired{d}{l}.npz") as f:
                assert f["ok"].shape == (184320, 4)
                assert np.array_equal(f["ok"], f["y"] > np.exp(-0.04 / 0.06))
                assert np.array_equal(
                    f["method"], np.tile(np.repeat(np.arange(5), 1536), 24)
                )
                assert np.array_equal(
                    f["task"], np.tile(np.repeat([6, 7, 8], 512), 120)
                )
                if d == 3:
                    assert np.array_equal(f["y"][:, ::2], f["y"][:, 1::2])
                    assert (f["raw"] % 2 == 0).all()
    assert np.isclose(tail(np.array([0.2, 0.1]), np.array([0.02, 0.5])), 0.15)
    assert tail(np.array([0.2, 0.1]), np.zeros(2)) == 0
    for row in read("outcomes.csv"):
        assert (
            abs(float(row["success"]) - float(row["rescued"]) + float(row["lost"]))
            < 1e-8
        )
        if row["model"] == "early":
            assert all(float(row[k]) == 0 for k in ("saved", "success", "gain", "cvar"))
    print("20 reviews, 360 motors, 80 simultaneous cells, 8 paired panels verified")
    counts = np.load(R / "sac_counts.npy")
    assert counts.shape == (192, 2, 15)
    assert (counts[..., 0].sum(1) == 65536).all()
    ext = read("extension.csv")
    assert len(ext) == 12
    for row in ext:
        same = [
            x for x in ext if all(x[k] == row[k] for k in ("delay", "load", "mode"))
        ]
        assert len(same) == 2
        passed = all(
            float(x["success"]) >= 0
            and float(x["gain"]) >= 0
            and float(x["saving"]) > 0
            and float(x["tail"]) <= 0.15
            for x in same
        )
        assert passed == bool(int(row["allowed"]))
    for row in read("matched.csv"):
        assert abs(float(row["saved"])) < 1e-8
    for row in read("extension_test.csv"):
        d, l = int(row["delay"]) // 4, int(row["law"])
        with np.load(R / f"sac{d}{l}.npz") as data:
            a = data["raw"]
            assert len(a) == 147456
            if row["mode"] == "no_repeat":
                a = np.where(a == 3, 2, a)
            flags = [
                bool(int(x["allowed"]))
                for x in ext
                if x["mode"] == row["mode"]
                and x["delay"] == row["delay"]
                and x["law"] == row["law"]
            ]
            active = np.array(flags)[data["hit"].astype(int)]
            a = np.where(active, a, 2)
            b = (a == 0).astype(float) - (a == 3)
            ok = data["ok"].astype(float)
            dy = data["y"].astype(float)
            ix = np.arange(len(a))
            assert (
                abs(float(row["success"]) - 100 * (ok[ix, a] - ok[:, 2]).mean()) < 1e-9
            )
            assert (
                abs(float(row["gain"]) - 100 * (dy[ix, a] - dy[:, 2] + 0.01 * b).mean())
                < 1e-9
            )
    for panel, n in [("confirm", 360), ("repeat_hand", 108)]:
        hand = [
            json.loads(line) for line in (R / f"{panel}.jsonl").read_text().splitlines()
        ]
        assert len(hand) == n and not any(x["ok"] for x in hand)
        keys = {(x["seed"], x["i"], x["j"]) for x in hand}
        assert len(keys) == (72 if panel == "confirm" else 36)
    print("SAC follow-up, matched costs and ORCA controls verified")
    if Path("SHA256SUMS").exists():
        files = Path("SHA256SUMS").read_text().splitlines()
        for line in files:
            h, name = line.split("  ", 1)
            p = Path(name)
            import hashlib

            raw = p.read_bytes()
            if p.suffix not in (".pdf", ".npz", ".npy", ".png"):
                raw = raw.replace(b"\r\n", b"\n")
            assert hashlib.sha256(raw).hexdigest() == h, name
        for p in [*Path(".").glob("*.md"), *R.glob("*.md")]:
            for url in re.findall(r"\]\(([^)]+)\)", p.read_text(encoding="utf8")):
                assert url.startswith("https://") or (p.parent / url).exists(), url
        print(len(files), "artifacts and links verified")


if __name__ == "__main__":
    check()
