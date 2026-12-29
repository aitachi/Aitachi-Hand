"""Freeze only historical mount choices before simulating the 2 x 2 x 2 panel."""

import json

from audit_cal133 import tables
from audit_transfer131 import G


def freeze():
    score = sum(tables[k] for k in (133, 134, 135))
    return {
        "prior": score.sum(2).argmax(-1).tolist(),
        "measured": score.argmax(-1).tolist(),
        "counts": score.tolist(),
    }


if __name__ == "__main__":
    (G / "choices137.json").write_text(json.dumps(freeze(), indent=1) + "\n")
