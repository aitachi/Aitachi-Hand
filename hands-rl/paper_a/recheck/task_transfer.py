from grip import test

if __name__ == "__main__":
    test(
        "transfer",
        [
            (seed, s, i, j, [0, 0, 0] if variant == "base" else mode, variant)
            for s, mode in [
                ("oval", [1, 0.13, 0.15, -3, 0.75, 0]),
                ("hex", [1, 0.29, 0.12, -2, 0.5, 0, 0.06]),
                ("mild", [1, 0.045, 0.05, -2, 0.5, 0]),
            ]
            for seed in (44, 55, 66)
            for i in range(2)
            for j in range(6)
            for variant in ("base", "geometry", "active")
        ],
    )
