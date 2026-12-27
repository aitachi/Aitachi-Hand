"""Independent unseen offsets plus descriptive legacy replay."""

import sys

from nx_eval import arm, evaluate

if __name__ == "__main__":
    i = int(sys.argv[1])
    seeds = [0, 11, 22, 33, 44, 55]
    if i == 2:
        evaluate(
            "legacy",
            range(25, 32),
            [arm(str(s), s, 0, "unseen", "oracle") for s in seeds],
            3,
            830000,
        )
    else:
        evaluate(
            "repeat",
            [25, 27, 29, 31],
            [arm(str(s), s, kind="unseen", hint="match") for s in seeds[i::2]],
            10,
            8400000,
        )
