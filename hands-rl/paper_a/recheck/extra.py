"""Transfer and stress diagnostics. None assume that the main certificate transfers."""

from results import NAMES, R, ci, np, write


def extra():
    rows = []
    for name in [
        "full",
        "unchanged",
        "arm",
        *[f"lag{a}_{d}" for a in (0, 1) for d in (0, 4, 8, 12)],
    ]:
        data = dict(np.load(R / f"{name}.npz"))
        n = len(data["event"])
        y = data["y"].astype(float)
        ok = data["ok"].astype(float)
        if name.startswith("lag") and name.endswith("_12"):
            assert (data["candidate"] % 2 == 0).all()
        for label in ["candidate", "screened", "no_cvar"]:
            if label not in data:
                continue
            a = data[label]
            for group, m in [
                ("all", data["method"] >= 0),
                *[(k, data["method"] == j) for j, k in enumerate(NAMES)],
                ("late", data["event"] == 18),
            ]:
                i = np.arange(n)
                dy = y[i, a] - y[:, 2]
                ds = ok[i, a] - ok[:, 2]
                reads = np.array([0, 1, 1, 2])[a]
                mask = m.reshape(24, -1).sum(1)
                row = {
                    "panel": name,
                    "model": label,
                    "group": group,
                    "n": m.sum(),
                    "harm": (m & (ds < 0)).sum(),
                    "rescue": (m & (ds > 0)).sum(),
                }
                for k, v in [
                    ("gain", dy + 0.01 * (1 - reads)),
                    ("success", ds),
                    ("reads", reads),
                    ("base", ok[:, 2]),
                    ("rate", ok[i, a]),
                ]:
                    row[k], row[k + "_lo"], row[k + "_hi"] = ci(
                        (m * v).reshape(24, -1).sum(1) / mask
                    )
                losses = np.sort((-dy[m]).clip(0))[::-1]
                z = 0.02 * len(losses)
                j = int(z)
                row["cvar98"] = (losses[:j].sum() + (z - j) * losses[j]) / z
                rows.append(row)
                if group == "all":
                    print(
                        name,
                        label,
                        *[
                            round(100 * row[k], 3)
                            for k in [
                                "gain",
                                "success",
                                "success_lo",
                                "success_hi",
                                "reads",
                                "base",
                                "rate",
                                "cvar98",
                            ]
                        ],
                    )
    write("external.csv", rows)


if __name__ == "__main__":
    extra()
