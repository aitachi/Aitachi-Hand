"""Replicate the grasp cycle interaction on six independent training seeds."""

import json
import sys
from multiprocessing import Pool

import prior_full as p


def run(args):
    task, seed, method, scale, smoke = args
    steps = 4608 if smoke else p.BUDGET[task]
    p.ROOT = (
        p.Path(__file__).resolve().parents[1]
        / ("pilot141" if smoke else "cycle141")
        / scale
    )
    dest = p.ROOT / str(steps) / f"{task}_{method}_{seed}.json"
    marker = dest.with_suffix(".rates")
    expected = [0.00015 if scale == "half" else 0.0003, 0.0003, 0.0003]
    if dest.exists():
        assert json.loads(marker.read_text()) == expected
        return
    old = p.train.make_algo

    def setup(*a, **kw):
        m = old(*a, **kw)
        groups = [opt.param_groups[0] for opt in (m.opt_pi, m.opt_q, m.opt_a)]
        assert [g["lr"] for g in groups] == [0.0003] * 3
        groups[0]["lr"] = expected[0]
        actual = [g["lr"] for g in groups]
        assert actual == expected
        marker.write_text(json.dumps(actual))
        return m

    p.train.make_algo = setup
    try:
        p.job((task, method, seed, steps, "cpu"))
        assert json.loads(marker.read_text()) == expected
    finally:
        p.train.make_algo = old


if __name__ == "__main__":
    smoke = "smoke" in sys.argv
    jobs = [
        ("graspseq", s, m, r, smoke)
        for s in range(2111, 2117)
        for r in ("full", "half")
        for m in ("sac", "sac_tr")
    ]
    with Pool(int(sys.argv[1])) as pool:
        pool.map(run, jobs[:4] if smoke else jobs, chunksize=1)
