import sys

sys.path.insert(0, "../recheck")
from grip import test

if __name__ == "__main__":
    test(
        "orca",
        [
            (s, "hex", i, j, [1, 0.4, 0.2, -2, 0, 0], mode)
            for s in (44, 55, 66)
            for i in (52, 53)
            for j in range(6)
            for mode in ("geometry", "active")
        ],
    )
