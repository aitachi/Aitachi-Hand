from grip import test

if __name__ == "__main__":
    test(
        "brake",
        [
            (11, "oval", i, 2, [1, b, 0.15, h, 0.75, a])
            for b, h in [(0.1, -3), (0.1, -2), (0.13, -3), (0.075, -3)]
            for a in [0, 0.06]
            for i in range(4)
        ],
    )
