from grip import test

if __name__ == "__main__":
    test(
        "drift",
        [
            (11, "oval", i, 2, [1, 0.10, 0.15, h, s])
            for h in [-2, -3, -4]
            for s in [0.75, 1.4, 2.1]
            for i in range(3)
        ],
    )
