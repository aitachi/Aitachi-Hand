from digit import execute

if __name__ == "__main__":
    execute(
        "hand",
        [
            (s, i, j, 3, 0.35, 4.5, a, d)
            for s in [44, 55, 66]
            for i in [46, 47]
            for j in range(6)
            for a, d in [(0, 0), (1, 0), (1, 0.15)]
        ],
    )
