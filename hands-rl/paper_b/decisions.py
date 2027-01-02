"""Descriptive selector audit. Each comparison clusters all branches by training seed."""

from analyze import pd, np, locked, inference


def main():
    df = pd.read_csv("fork.csv")
    keys = ["task", "algo", "seed", "update"]
    assert len(df) == 6912 and not df.duplicated(keys + ["arm"]).any()
    L = locked().set_index(["task", "algo"])
    rows = []
    for key, h in df.groupby(keys):
        h = h.set_index("arm")
        loc = L.loc[key[:2]]
        picks = {
            "mse_min": h.mse.idxmin(),
            "var_min": h.variance.idxmin(),
            "split_return": h.selection.idxmax(),
            "hindsight": h.evaluation.idxmax(),
            "locked_fixed": loc.fixed,
            "locked_dynamic": loc.dynamic,
        }
        for name, pick in picks.items():
            r = h.loc[pick]
            rows.append(
                dict(
                    zip(keys, key),
                    rule=name,
                    choice=pick,
                    realized=r.evaluation,
                    gap=h.evaluation.max() - r.evaluation,
                    vs_fixed=r.evaluation - h.loc[loc.fixed, "evaluation"],
                    first=int(r.evaluation == h.evaluation.max()),
                )
            )
    out = pd.DataFrame(rows)
    out.to_csv("choices.csv", index=False)
    results = []
    for name, x in out.groupby("rule"):
        results.append(
            dict(
                rule=name,
                optimistic_gap=x.gap.mean(),
                first=x["first"].mean(),
                **inference(x.groupby("seed").vs_fixed.mean()),
            )
        )
    res = pd.DataFrame(results)
    res.to_csv("decision.csv", index=False)
    print(
        res[["rule", "optimistic_gap", "first", "delta", "lo", "hi"]].to_string(
            index=False
        )
    )
    for arm in ["mse", "variance", "mid", "trajectory"]:
        ix = df[df.arm == arm].set_index(keys)
        s = df[df.arm == "score"].set_index(keys)
        print(
            arm,
            "relative to score",
            (ix.mse < s.mse).mean(),
            (ix.variance < s.variance).mean(),
            (ix.evaluation > s.evaluation).mean(),
            (ix.evaluation - s.evaluation).mean(),
        )
    print(out[out.rule == "split_return"].groupby(["task", "update"]).vs_fixed.mean())


if __name__ == "__main__":
    main()
