from grip import test

if __name__ == "__main__":
    test(
        "omission",
        [
            (seed, "oval", i, j, mode, label)
            for seed in (44, 55, 66)
            for i in range(2)
            for j in range(6)
            for label, mode in [
                ("no_brake", [1, 0.13, 0.15, -3, 0.75]),
                ("no_drift", [1, 0.13, 0.15, 0, 0, 0]),
                ("no_outline", [0, 0.13, 0.15, -3, 0.75, 0]),
            ]
        ],
    )
