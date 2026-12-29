"""Short numerical replication. No inference on full-budget task performance."""

import hashlib
import json
from multiprocessing import Pool
from pathlib import Path

import prior_full as p

ROOT = Path(__file__).resolve().parent


def run(k):
    task, seed, repeat = k
    p.ROOT = ROOT / f"port{repeat}"
    p.job((task, "sac_tr", seed, 8192, "cpu"))
    folder = p.ROOT / "8192"
    result = json.loads((folder / f"{task}_sac_tr_{seed}.json").read_text())
    stats = json.loads(
        (folder / "raw" / task / f"sac_tr_dense_s{seed}.json").read_text()
    )["last_train_metrics"]
    return [k, result, stats]


if __name__ == "__main__":
    source = {
        str(f.relative_to(ROOT)): hashlib.sha256(f.read_bytes()).hexdigest()
        for f in ROOT.rglob("*.py")
    }
    with Pool(2, maxtasksperchild=1) as pool:
        rows = pool.map(
            run,
            [
                (t, s, r)
                for r in (0, 1)
                for t in ("nav", "graspseq")
                for s in (2211, 2212)
            ],
            chunksize=1,
        )
    (ROOT / "port142.json").write_text(
        json.dumps(
            [source, p.torch.__version__, rows], allow_nan=False, separators=(",", ":")
        )
    )
