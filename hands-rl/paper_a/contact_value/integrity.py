"""Check tracked content, local links, paired labels and independent motor rows."""

import hashlib
import re
from pathlib import Path

import numpy as np


def check():
    lines = Path("SHA256SUMS").read_text().splitlines()
    for line in lines:
        digest, filename = line.split("  ", 1)
        p = Path(filename)
        body = p.read_bytes()
        if p.suffix in {".md", ".py", ".csv", ".json"}:
            body = body.replace(b"\r\n", b"\n")
        assert hashlib.sha256(body).hexdigest() == digest, filename
    links = 0
    for p in Path(".").rglob("*.md"):
        for target in re.findall(r"\]\(([^)]+)\)", p.read_text(encoding="utf8")):
            if not target.startswith("https://"):
                assert (p.parent / target).exists(), target
                links += 1
    actors = []
    for i in range(1, 25):
        with np.load(f"runs/hold{i}.npz") as d:
            assert np.all(d["seed"] == 6400 + i)
            actors.extend(d["w"])
            y = d["y"]
            assert y.shape == (15, 5, 192, 3) and np.isfinite(y).all()
            assert np.array_equal(y[:, 4, :, 0], y[:, 4, :, 1])
            assert (y[:, 0:1, :, 0] == y[:, :, :, 0]).all()
            assert np.array_equal(y[:, 0, :, 1], y[:, 0, :, 2])
    assert len(np.unique(actors, axis=0)) == 360
    print(
        len(lines),
        "files verified,",
        links,
        "local links, 360 distinct motor rows and 276480 usable pairs",
    )


if __name__ == "__main__":
    check()
