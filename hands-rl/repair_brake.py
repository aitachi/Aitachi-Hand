"""Branch the same MuJoCo state at 7.80 s to isolate the 64 ms ramp."""

import copy
import json
import sys

import mujoco
import numpy as np

from bare import OUT, Engine, score


class Fork(Engine):
    def advance(self, path, pinch=None):
        if self.i != 3900:
            return super().advance(path, pinch)
        assert len(path) == 160
        branch = copy.copy(self)
        branch.d = copy.copy(self.d)
        branch.x = self.x.copy()
        branch.command = self.command.copy()
        Engine.advance(branch, np.repeat(path[-1:], 160, axis=0))
        super().advance(path, pinch)
        self.trial = {}
        for key, e in (("step", branch), ("ramp", self)):
            stats = score(e.x)
            stats["first64_peak"] = float(
                np.linalg.norm(e.x[3900:3932, 26:29], axis=1).max()
            )
            self.trial[key] = stats


def run():
    e = Fork()
    trials = []
    for seed in range(190000, 190048):
        e.reset(seed, error=0.00018)
        for _ in range(20):
            if e.step(np.zeros(3))[2]:
                break
        assert e.i == 4060 and e.result["spin"] == e.trial["ramp"]["spin"]
        trials.append(dict(sample=seed, **e.trial))
    result = {"mujoco": mujoco.__version__, "trials": trials}
    (
        OUT / ("brake_windows.json" if sys.platform == "win32" else "brake_pairs.json")
    ).write_text(json.dumps(result, indent=1) + "\n")


if __name__ == "__main__":
    run()
