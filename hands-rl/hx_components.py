"""New starts plus original release-panel reproducibility checks."""

from functools import partial

from cg import read, write
from hx_release import OUT, Pool, prepare, run

if __name__ == "__main__":
    prepare([26, 28, 30], ["round", "fillet90", "hex"])
    prev = read(OUT / "release.json")
    old = [tuple(x[0][0]) for x in prev]
    fresh = [(*c[:2], c[2] + 3000000, *c[3:]) for c in old]
    with Pool(10) as pool:
        rows = pool.map(partial(run, decompose=True), old + fresh, chunksize=1)
    for (out, traces, parts), (ref, windows) in zip(rows, prev):
        assert traces == windows
        for a, b in zip(out[1:], ref[1:]):
            assert a["ok"] == b["ok"] and a["spin"] == b["spin"]
    write(OUT / "components.json", rows)
