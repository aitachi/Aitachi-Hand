"""Check paired traces by update order, avoiding extraction of archive paths."""

import hashlib
import json
import tarfile
from pathlib import Path

import numpy as np

D = Path(__file__).resolve().parent
traces = {}
for host in (2, 3):
    with tarfile.open(D / f"trace144_{host}.tgz") as f:
        assert len(f.getnames()) == 6
        for mode in ["native", "avx2"]:
            for seed in (2211, 2311, 2411):
                version, isa, events = json.load(
                    f.extractfile(f"trace144_{mode}_{seed}.json")
                )
                assert all(len(v) == 64 for k, v in events)
                traces[host, mode, seed] = events
            print(host, mode, version, isa, len(events))
for i, j in [
    ((2, "native"), (3, "native")),
    ((2, "avx2"), (3, "avx2")),
    ((2, "native"), (2, "avx2")),
    ((3, "native"), (3, "avx2")),
]:
    for seed in (2211, 2311, 2411):
        a, b = traces[*i, seed], traces[*j, seed]
        assert [k for k, v in a] == [k for k, v in b]
        changes = [(idx, k) for idx, ((k, x), (_, y)) in enumerate(zip(a, b)) if x != y]
        print(
            i,
            j,
            seed,
            changes[:3],
            next((t for t in changes if t[1] == "after"), None),
            len(changes),
        )
print([k for k, v in a][:10], [k for k, v in a][248:266])
for seed in (2211, 2311, 2411):
    batches = []
    for host in (2, 3):
        with tarfile.open(D / f"first144_{host}.tgz") as f:
            batch = json.load(f.extractfile(f"first144_{seed}.json"))
        arrays = {k: np.array(v, dtype="<f4") for k, v in batch.items()}
        digest = hashlib.sha256(
            b"".join(x.tobytes() for x in arrays.values())
        ).hexdigest()
        for tag in ("native", "avx2"):
            trace = traces[host, tag, seed]
            assert trace[0] == ["buffer64", digest] and len(trace) == 544
            assert trace == traces[host, "native", seed]
        batches.append(arrays)
    a, b = [traces[h, "native", seed] for h in (2, 3)]
    assert all(a[k] == b[k] for k in range(252) if k % 4)
    assert all(a[k] != b[k] for k in range(252, 256))
    for k, x in batches[0].items():
        diff = abs(x - batches[1][k])
        assert (diff.max() == 0) == (k in ("obs", "act", "done"))
        print(seed, k, np.count_nonzero(diff), diff.max())
