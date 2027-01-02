"""Post-hoc influence of leaving out one task, algorithm or intervention stage."""

from pathlib import Path
import sys
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
from analyze import inference


def main():
    df = pd.read_csv(ROOT / "paired.csv")
    rows = []
    for name in ["task", "algo", "update"]:
        for value in df[name].unique():
            block = (
                df[df[name] != value]
                .groupby(["seed", "horizon"])
                .split_return.mean()
                .unstack()
            )
            rows.append(
                dict(
                    factor=name,
                    omitted=value,
                    first=block[1].mean(),
                    last=block[16].mean(),
                    **inference(block[16] - block[1]),
                )
            )
    out = pd.DataFrame(rows).drop(columns=["within_band", "l90", "u90"])
    out.to_csv(ROOT / "omissions.csv", index=False)
    print(
        out[["factor", "omitted", "first", "last", "delta", "lo", "hi"]].to_string(
            index=False
        )
    )


if __name__ == "__main__":
    main()
