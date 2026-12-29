from shield import execute

if __name__ == "__main__":
    execute(
        "hand",
        [
            (s, i, j, *p)
            for s in (44, 55, 66)
            for i in (26, 27)
            for j in range(6)
            for p in [(0, 1, 0), (1, 1, 5), (1, 0.5, 5), (2, 0.5, 5), (2, 0.25, 4)]
        ],
    )
