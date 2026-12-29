from shield import execute

if __name__ == "__main__":
    variants = [(0, 1, 0, 0), (1, 0.35, 4.5, 0), (2, 0.35, 4.5, 0), (2, 0.35, 4.5, 6)]
    execute(
        "hold",
        [
            (seed, i, j, *p, 1, 0.35)
            for seed in (44, 55, 66)
            for i in (30, 31, 32, 33)
            for j in range(6)
            for p in variants
        ],
    )
