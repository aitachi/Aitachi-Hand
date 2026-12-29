"""Re-fit all archived decision tables after one-at-a-time experiments."""

import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from decision import OLD, R, fit, read, stats
from report import locked


def check():
    winner, _, _ = locked()
    d = read(OLD / "dev0.npz")
    ranks = []
    for i in range(1, 21):
        train = read(R / f"fit{i}.npz")
        c = json.loads((R / f"config{i}.json").read_text())
        t = fit(train, c)
        np.testing.assert_allclose(
            t, np.load(R / f"table{i}.npy"), atol=1e-12, rtol=1e-10
        )
        rows = stats(d, c, t)
        with open(R / f"score{i}.csv") as f:
            for a, b in zip(rows, csv.DictReader(f), strict=True):
                for k, v in a.items():
                    if k == "group" or v == "":
                        assert v == b[k]
                    else:
                        assert abs(float(b[k]) - v) < 1e-10, (i, k)
        ranks.append(
            (
                min(0.0, *(row[k] for row in rows[:6] for k in ["net", "success"])),
                rows[0]["skip"],
                rows[0]["net"],
                -i,
            )
        )
    assert winner == -max(ranks)[-1]
    print("All 20 fits, 160 group rows and the selection rule reproduced.")
    if Path("SHA256SUMS").exists():
        lines = Path("SHA256SUMS").read_text().splitlines()
        for line in lines:
            digest, name = line.split("  ", 1)
            p = Path(name)
            body = p.read_bytes()
            if p.suffix in {".jsonl", ".csv", ".json", ".md", ".py"}:
                body = body.replace(b"\r\n", b"\n")
            assert hashlib.sha256(body).hexdigest() == digest, name
        print(len(lines), "verified files")


if __name__ == "__main__":
    check()
