"""Check equal sources, within-host repeatability and between-host outcome differences."""

import csv
import gzip
import json
import sys
from pathlib import Path

import numpy as np

D = Path(__file__).resolve().parent
active = "--active" in sys.argv
if active:
    sys.argv.remove("--active")
name = "active142" if active else "port142"
path = D / f"{name}.json.gz"
if len(sys.argv) > 1:
    assert len(sys.argv) == 3
    records = [json.loads(Path(f).read_text()) for f in sys.argv[1:]]
else:
    records = json.loads(gzip.decompress(path.read_bytes()))
assert records[0][0] == records[1][0]
print("source files", len(records[0][0]))
data = {}
for host, (_, version, rows) in enumerate(records, 2):
    print(host, version)
    assert len(rows) == 8
    for (t, s, r), a, stats in rows:
        assert a[:4] == [t, "sac_tr", s, 8192] and len(a[4]) == 1
        assert stats["tr_updates"] == 1056 and 0 <= stats["tr_max_accepted"] <= (
            0.001 if active else 0.01
        )
        assert np.isfinite(list(stats.values())).all()
        for z in a[4][0].values():
            assert np.shape(z) == (9, 64) and np.isfinite(z).all() and z[3] == z[8]
        assert np.isin(a[4][0]["ok"], [0, 1]).all()
        assert (host, t, s, r) not in data
        data[host, t, s, r] = [a[4][0], stats]
with (D / f"{name}.csv").open("w", newline="") as f:
    w = csv.writer(f, lineterminator="\n")
    w.writerow(
        [
            "task",
            "seed",
            "pair",
            "equal",
            "native_success_changes",
            "native_outcome_changes",
            "native_length_changes",
            "backtrack_a",
            "backtrack_b",
        ]
    )
    for t in ("hopper", "walker") if active else ("nav", "graspseq"):
        for s in (2211, 2212):
            for i, j, r, label in [
                (2, 2, 1, "within2"),
                (3, 3, 1, "within3"),
                (2, 3, 0, "across"),
            ]:
                a = data[i, t, s, 0]
                b = data[j, t, s, r]
                row = [
                    t,
                    s,
                    label,
                    int(a == b),
                    *[
                        int(np.count_nonzero(np.array(a[0][k][8]) != b[0][k][8]))
                        for k in ("ok", "outcome", "length")
                    ],
                    *[z[1]["tr_backtracks_total"] for z in (a, b)],
                ]
                w.writerow(row)
                print(*row)
if len(sys.argv) > 1:
    path.write_bytes(
        gzip.compress(
            json.dumps(records, allow_nan=False, separators=(",", ":")).encode(),
            mtime=0,
        )
    )

for task in ("hopper", "walker") if active else ("nav", "graspseq"):
    for seed in (2211, 2212):
        x, y = [data[h, task, seed, 0][0] for h in (2, 3)]
        delta = abs(np.array(x["outcome"][8]) - y["outcome"][8])
        print(
            task,
            seed,
            "hits",
            sum(x["ok"][8]),
            sum(y["ok"][8]),
            "outcome abs median max",
            np.median(delta),
            delta.max(),
        )
