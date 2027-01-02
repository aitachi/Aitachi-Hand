from train import ARMS, TASKS, ALG
import pandas as pd


def select():
    rows = []
    for name in TASKS:
        df = pd.read_csv(f"tune/{name}.csv")
        assert len(df) == 144 and df.seed.nunique() == 6
        for a in ALG:
            g = df[df.algo == a].groupby("arm").final.mean()
            f = g.loc[ARMS[:4]].idxmax()
            d = g.loc[ARMS[4:]].idxmax()
            rows.append(
                dict(
                    task=name, algo=a, fixed=f, dynamic=d, tuning_difference=g[d] - g[f]
                )
            )
    return pd.DataFrame(rows)


if __name__ == "__main__":
    df = select()
    print(df.to_string(index=False))
    df.to_csv("locked.csv", index=False)
