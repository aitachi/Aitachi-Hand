"""Sensitivity to the actuator reserve. Use unscaled actions and hard saturation."""

from multiprocessing import Pool
from pathlib import Path

import stage
import stage_full


def run(x):
    stage.CLIP = True
    stage.ROOT = Path(__file__).resolve().parents[1] / "clip97"
    stage_full.run(x)


if __name__ == "__main__":
    with Pool(12) as pool:
        pool.map(
            run,
            [
                (t, m, s)
                for s in (606, 707, 808, 909, 1010)
                for t in ("hopper", "walker")
                for m in ("ppo", "drift")
            ],
            chunksize=1,
        )
