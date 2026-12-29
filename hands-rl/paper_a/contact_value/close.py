"""Human review required before the next fit."""

import csv
import json
import sys

from gate import METHODS, P, read


def review(i, note):
    assert len(note) > 25
    with (P / f"audit{i}.csv").open() as h:
        rows = list(csv.DictReader(h))
    d = read("fit" + str(i))
    info = json.loads(str(d["meta"]))
    assert info["width"] == 12288 and len(rows) >= 16
    scores = d["curve"].reshape(5, -1, 24)
    stat = [
        f"## 第 {i} 轮复审",
        f"训练种子 {6100 + i}，{info['steps']:,} 步。GPU {info['gpu']}，训练段平均利用率 {info['avg']:.1f}%，中位数 {info['median']:.1f}%，最高温度 {info['temp']:.0f}°C。[配置](config{i}.json) · [原始统计](audit{i}.csv)",
        "五个控制器族首末平均步奖励。"
        + "，".join(
            f"{m.upper()} {r[:, 0].mean():.4f} → {r[:, -1].mean():.4f}"
            for m, r in zip(METHODS, scores, strict=True)
        )
        + "。",
        note,
        "净分和读数价值均为 100 倍效用。差值相对所有及时读数都买。等量随机在控制器与延迟内计算，子组未另行配平。空白表示没有跳过的有效读数。",
    ]
    table = [
        "| 组别 | 净分 | 差值 | 购买率 % | 跳过预测 | 跳过实值 | 相对随机 | 达标率 % |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        table.append(
            "| "
            + r["group"]
            + " | "
            + " | ".join(
                f"{100 * float(r[k]):.4f}" if r[k] else ""
                for k in [
                    "net",
                    "diff",
                    "buy",
                    "skip_pred",
                    "skip_gain",
                    "timing",
                    "success",
                ]
            )
            + " |"
        )
    with (P / f"review{i}.md").open("x", encoding="utf8", newline="\n") as h:
        h.write("\n\n".join(stat) + "\n\n" + "\n".join(table) + "\n")
    print("closed", i)


if __name__ == "__main__":
    review(int(sys.argv[1]), sys.argv[2])
