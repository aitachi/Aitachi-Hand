"""Expanded budget. Keep the original observation and residual interface."""

import sys
from multiprocessing import Pool
from pathlib import Path

import gx
import gx_train as train

OUT = Path(__file__).resolve().parent / "handoff"
gx.OUT = train.OUT = OUT
train.N = 8192
if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    jobs = [(a, s) for a in ("ppo", "sac", "td3", "trpo") for s in (11, 22, 33)]
    if sys.argv[1:] == ["extra"]:
        jobs = [(a, 44) for a in ("ppo", "sac", "td3", "trpo")]
    elif len(sys.argv) > 1:
        jobs = [jobs[int(i)] for i in sys.argv[1:]]
    gx.prepare([26, 28, 30], gx.TRAIN)
    with Pool(len(jobs)) as p:
        p.map(train.train, jobs, chunksize=1)
