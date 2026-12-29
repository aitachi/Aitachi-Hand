from grip import test

if __name__ == "__main__":
    test(
        "track",
        [
            (11, s, i, 2, m)
            for s, ms in [
                (
                    "oval",
                    [[1, 0.12, 0.15, -3, 1.05, 0], [1, 0.12, 0.15, -3, 0.9, 0, 0.014]],
                ),
                (
                    "hex",
                    [
                        [1, b, 0.12, -2, 0.5, 0, k]
                        for b in [0.29, 0.43, 0.55]
                        for k in [0.02, 0.06, 0.12]
                    ],
                ),
            ]
            for m in ms
            for i in range(4)
        ],
    )
