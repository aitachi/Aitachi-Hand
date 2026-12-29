"""Close one experiment with observed statistics and a human interpretation."""

import csv
import sys

from study import P, read


def close(i, comment):
    data = read(f"fit{i}")
    with (P / f"score{i}.csv").open() as h:
        rows = list(csv.DictReader(h))
    assert len(rows) == 10 and len(comment) > 28
    r = rows[0]

    def pct(k, v=r):
        return f"{100 * float(v[k]):.4f}"

    body = [
        f"## 第 {i} 轮",
        f"设备 {data['gpu']}，48 个 PPO 控制器首末迭代平均步奖励 {data['curve'][:, 0].mean():.5f} → {data['curve'][:, -1].mean():.5f}。参数见 [配置](cfg{i}.json)，[分组原表](score{i}.csv)。",
        f"开发集净分 {pct('net')}，购买率 {pct('buy')}%，达标率 {pct('success')}%。相对始终购买 {pct('d_always')} [{pct('lo_always')}, {pct('hi_always')}]，相对从不购买 {pct('d_never')}，相对等量随机 {pct('d_matched')} [{pct('lo_matched')}, {pct('hi_matched')}]，相对等待时沿用旧读数 {pct('d_blind')}。区间按 12 个并行策略行配对，仅供开发诊断，单位为分。",
        "| 分组 | 购买率 % | 净分 | 相对始终购买 | 相对等量随机 |\n|---|---:|---:|---:|---:|\n"
        + "\n".join(
            "| "
            + x["group"]
            + " | "
            + " | ".join(pct(k, x) for k in ["buy", "net", "d_always", "d_matched"])
            + " |"
            for x in rows[1:]
        ),
        comment,
    ]
    target = P / f"review{i}.md"
    with target.open("x", encoding="utf8", newline="\n") as h:
        h.write("\n\n".join(body) + "\n")
    print("Reviewed", i)


if __name__ == "__main__":
    close(int(sys.argv[1]), sys.argv[2])
