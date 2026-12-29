from shield import execute

if __name__ == "__main__":
    execute(
        "stroke",
        [
            (33, i, j, 2, 0.35, 4.5, s, p, g)
            for s, p, g in [
                (0, 1, 0.35),
                (3, 1, 0.35),
                (6, 1, 0.35),
                (3, 0.7, 0.45),
                (6, 0.7, 0.45),
            ]
            for i in [28, 29]
            for j in (0, 2, 4)
        ],
    )
