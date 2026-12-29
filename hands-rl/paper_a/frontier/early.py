"""New starts after seeing overload at step 61. Compare with and without prefix projection."""

from shield import execute

if __name__ == "__main__":
    execute(
        "early",
        [
            (s, i, j, k, 0.35, 4.5, 0, 1, 0.35)
            for s in (44, 55, 66)
            for i in (34, 35, 36, 37)
            for j in range(6)
            for k in (2, 3)
        ],
    )
