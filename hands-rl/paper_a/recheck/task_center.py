from hex_check import Pool, json, test

if __name__ == "__main__":
    with Pool(3) as pool, open("runs/center.jsonl", "x") as f:
        f.writelines(
            json.dumps(r, default=float) + "\n"
            for r in pool.imap(
                test,
                [
                    (33, i, 0, g, 3, c, p)
                    for g in (0.4, 0.51)
                    for c in (0.35, 0.75, 1.25)
                    for p in (2.0, 4.0, 6.5)
                    for i in range(4)
                ],
            )
        )
