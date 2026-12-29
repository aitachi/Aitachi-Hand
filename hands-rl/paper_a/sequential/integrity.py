"""Verify exact archived files (LF), report links, equipment logs and data invariants."""

import csv
import hashlib
import json
import re
from pathlib import Path

import numpy as np


def check():
    root = Path(".")
    lines = (root / "SHA256SUMS").read_text().splitlines()
    for line in lines:
        digest, p = line.split("  ", 1)
        assert hashlib.sha256(Path(p).read_bytes()).hexdigest() == digest, p
    links = 0
    for p in list(root.glob("*.md")) + list(root.glob("runs/*.md")):
        for target in re.findall(r"\]\(([^)]+)\)", p.read_text(encoding="utf8")):
            if target.startswith(("http", "../")):
                continue
            assert (p.parent / target).exists(), target
            links += 1
    for name, log in [("long", "util"), ("wide", "smi")]:
        for i in [0, 1, 3]:
            with np.load(f"runs/{name}{i}.npz") as f:
                info = json.loads(str(f["info"]))
                m = np.loadtxt(f"runs/{log}{i}.csv", delimiter=",", ndmin=2)
                assert abs(info["mean"] - m[:, 0].mean()) < 1e-8
                assert f["curve"].shape == (
                    info["n"] * 3,
                    128 if name == "long" else 32,
                )
                assert info["steps"] == f["curve"].size * 32 * (
                    4096 if name == "long" else 512
                )
    with open("decomposition.csv") as h:
        for row in csv.DictReader(h):
            gap = float(row["gap"])
            assert abs(gap - float(row["targeting"]) - float(row["volume"])) < 1e-10
            assert (
                abs(
                    gap
                    - float(row["skip"])
                    * (float(row["cost"]) - float(row["skipped_value"]))
                )
                < 1e-10
            )
    print(
        len(lines),
        "file hashes OK;",
        links,
        "internal links OK; telemetry and identities OK",
    )


if __name__ == "__main__":
    check()
