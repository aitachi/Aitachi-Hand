"""Recheck a frozen study without a GPU."""

import csv
import hashlib
import json
import re
from pathlib import Path

import numpy as np
from scipy.stats import binom

from allocation import envelopes
from inference import GRID, POL, cp, limits
from lock import R, verify
from report import tail


def rows(f):
    return list(csv.DictReader(Path(f).read_text().splitlines()))


def check():
    scores = []
    for i in range(1, 21):
        z = json.loads((R / f"fit{i}.json").read_text())
        a = np.array(z["rows"])
        assert a.shape == (4, 5) and z["i"] == i and np.isfinite(a).all()
        scores.append(
            (
                sum((x > 0 and y >= 0 and b > 0) for x, y, b, _, _ in a),
                a[:, 0].mean(),
                -i,
            )
        )
        with np.load(R / f"net{i}.npz") as f:
            assert f["curve"].shape == (z["config"]["epochs"], 3, 40)
            assert all(np.isfinite(f[k]).all() for k in f.files)
    assert -max(scores)[2] == verify() == 15
    weights = []
    for j in range(24):
        with np.load(R / f"motor{j}.npz") as f:
            assert (f["seed"] == 9201 + j).all() and f["kl"].max() <= 0.010001
            weights.extend(f["w"])
    assert len(np.unique(weights, axis=0)) == 360
    a = np.load(R / "counts.npy")
    assert a.shape == (64, 4, 2, 4, 10, 16)
    assert (a[..., 0].sum(-1) == 65536).all()
    assert (a[:, :, :, 1:, :, 3] == 0).all()
    x = a.sum(0)
    assert np.array_equal(
        x[:, :, :, :, 0], np.broadcast_to(x[:, :, 0:1, :, 0], x[:, :, :, :, 0].shape)
    )
    eps = 0.05 / 4160
    for k, n in [
        (x[..., 2], x[..., 1] + x[..., 2]),
        (x[..., 4], x[..., 3] + x[..., 4]),
        (x[..., 5], x[..., 0]),
    ]:
        lo = cp(k, n, eps)
        assert (lo[k == 0] == 0).all()
        assert np.max(np.abs(binom.sf(k - 1, n, lo)[k > 0] - eps)) < 1e-10
    assert cp(0, 0, eps) == 0 and cp(1, 1, eps) < 0.5
    assert cp(100, 100, eps) > 0.5
    z, u = limits(x, eps)
    for group in rows("decisions.csv"):
        if group["batches"] != "64" or group["screen"] != "joint":
            continue
        k = group["plan"]
        if k == "reference":
            assert float(group["q"]) == 0
            continue
        from inference import NAMES

        d = int(group["delay"]) // 4
        g = NAMES.index(group["method"]) * 2 + int(group["load"])
        sub = (d, slice(None), POL.index(k), g)
        assert ((z["success"][sub] >= 0) | (z["success_sign"][sub] > 0)).all()
        assert ((z["saving"][sub] > 0) | (z["cost_sign"][sub] > 0)).all()
        assert (z["paired_gain"][sub] > 0).all()
        assert (GRID + float(group["q"]) * u[sub] / 0.02).min(1).max() <= 0.1500001
    b, u = envelopes(x)
    for idx, r in enumerate(rows("allocation.csv")):
        d, g = divmod(idx, 10)
        w = np.array([float(r[k]) for k in POL])
        assert (w >= 0).all() and w.sum() <= 1 + 1e-12
        assert (np.einsum("lki,k->li", b[d, :, :, g], w) >= -1e-12).all()
        assert (GRID + np.einsum("lkt,k->lt", u[d, :, :, g], w) / 0.02).min(
            1
        ).max() <= 0.1500001
    for d, l in np.ndindex(4, 2):
        with (
            np.load(R / f"paired{d}{l}.npz") as f,
            np.load(R / f"legacy{d}{l}.npz") as old,
        ):
            assert f["ok"].shape == (184320, 4)
            assert hashlib.sha256(f["y"].tobytes()).hexdigest() == str(old["digest"])
            assert np.array_equal(
                f["method"], np.tile(np.repeat(np.arange(5), 1536), 24)
            )
            assert np.array_equal(f["task"], np.tile(np.repeat([6, 7, 8], 512), 120))
            y = f["y"]
            assert np.all(
                (f["ok"] == (y > np.exp(-0.04 / 0.06)))
                | (np.abs(y - np.exp(-0.04 / 0.06)) < 1e-6)
            )
            p = f["plans"]
            assert np.array_equal(p[:, 1], np.minimum(p[:, 0], 2))
            assert (p[:, 1:] < 3).all() and np.array_equal(
                f["raw"], p[:, 0 if d < 2 else 2]
            )
            if d == 3:
                assert np.array_equal(y[:, ::2], y[:, 1::2]) and not (p % 2).any()
    for r in rows("outcomes.csv"):
        assert abs(float(r["success"]) - float(r["rescued"]) + float(r["lost"])) < 1e-8
    assert len(rows("matched.csv")) == 8 and all(
        abs(float(r["saved"])) < 1e-8 for r in rows("matched.csv")
    )
    hand = [json.loads(line) for line in (R / "hold.jsonl").read_text().splitlines()]
    assert len(hand) == 288
    assert len({(x["seed"], x["i"], x["j"]) for x in hand}) == 72
    print(
        "Verified 20 fits, 360 motors, 320 calibration strata, 8 panels and 288 hand trials"
    )
    early = [json.loads(line) for line in (R / "early.jsonl").read_text().splitlines()]
    assert len(early) == 144
    cases = lambda a: {(x["seed"], x["i"], x["j"]) for x in a}
    assert len(cases(early)) == 72 and not cases(early) & cases(hand)
    assert cases([r for r in early if r["mode_id"] == 2]) == cases(
        [r for r in early if r["mode_id"] == 3]
    )
    assert len(rows("transfer.csv")) == 30
    assert np.isclose(tail(np.array([0.2, 0.1]), np.array([0.02, 0.5])), 0.15)
    assert len(rows("decisions.csv")) == 480
    print(
        "Independent early-contact comparison, Holm family and fractional tail verified"
    )
    if Path("SHA256SUMS").exists():
        files = Path("SHA256SUMS").read_text().splitlines()
        for line in files:
            h, name = line.split("  ", 1)
            p = Path(name)
            raw = p.read_bytes()
            if p.suffix not in (".pdf", ".npz", ".npy", ".png"):
                raw = raw.replace(b"\r\n", b"\n")
            assert hashlib.sha256(raw).hexdigest() == h, name
        for p in [*Path(".").glob("*.md"), *R.glob("*.md")]:
            for url in re.findall(r"\]\(([^)]+)\)", p.read_text(encoding="utf8")):
                assert url.startswith("https://") or (p.parent / url).exists(), url
        print(len(files), "artifacts verified")


if __name__ == "__main__":
    check()
