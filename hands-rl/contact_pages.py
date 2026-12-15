"""Append the strict four-finger benchmark to the historical grip report."""

import json


def pages(c, D, heading, section, text, bar, green):
    data = json.loads((D / "contact/summary.json").read_text())
    demo = json.loads((D / "contact/final/demo.json").read_text())
    final = data["final"]
    names = ["old", "unbraked", "prior", "ppo", "sac", "cem"]
    labels = ["旧四指", "仅改动作", "分指卸力", "PPO", "SAC", "CEM"]

    def table(y, headers, rows):
        for i, row in enumerate([headers] + rows):
            for x, value in zip([40, 132, 220, 310, 398, 484], row):
                text(
                    y - 27 * i,
                    str(value),
                    x=x,
                    size=10,
                    color=green if i == 0 else "#122E46",
                )

    c.showPage()
    heading("04", "四指严格验收    /    每 2 毫秒核验掌面支撑")
    text(
        708,
        "主测含 100 个相同初态。每种算法有 3 个训练种子，对照策略仅运行一次。以下均为仿真。",
    )
    text(
        683,
        "单独满足某项条件仍可能失败。严格成功要求四指、支撑、转稳和碰撞等条件同时成立。",
    )
    rows = []
    for a, label in zip(names, labels):
        r = final[a]
        rows.append(
            [
                label,
                r["n"],
                r["fingers"],
                r["continuous"],
                r["settled"],
                f"{r['success']} ({r['pct']:.1f}%)",
            ]
        )
    table(635, ["控制器", "回合", "四指参与", "全程支撑", "3 秒转稳", "严格达标"], rows)
    section(421, "01   从动作周期到分阶段卸力")
    for i, s in enumerate(
        [
            "旧四指与新策略均沿用相同初始摆位。只优化 8 帧动作，严格成功率从 8% 升至 33%。",
            "开发集复盘显示，四指同时抬起会造成瞬时失载。按刹停所在相位选择关节目标，",
            "将食指与小指、中指与无名指分组卸力，成功率升至 70%。这是三种算法共用的起点。",
            "进一步学习残差的三种方法均未表现出稳定优势。部署到仿真演示时可先采用共享控制器。",
        ]
    ):
        text(386 - i * 22, s)
    section(265, "02   独立扰动测试    /    初始位姿扰动加倍")
    for j, (a, label) in enumerate(zip(names[2:], labels[2:])):
        y = 230 - j * 30
        text(y, label)
        bar(y, 137, 320, "#E5EFF3")
        pct = data["stress"][a]["pct"]
        bar(y, 137, pct * 3.2, green)
        text(y, f"{pct:.1f}%", 478)
    text(
        85,
        "各算法 300 回合复用 100 个扰动初态，未重新选权重。对初始摆位仍然敏感。",
        size=10,
    )
    text(
        61,
        "旧版原 100 个初态另行重放，原 43 个达标回合中 33 个承载力不足，严格通过 10 个。",
        size=10,
        color=green,
    )
    c.showPage()
    heading("05", "配对统计与四指推动证据")
    section(698, "01   主测成功率与成功回合用时")
    table(
        657,
        ["算法", "种子 11", "种子 22", "种子 33", "95% 区间 %", "P50/P95 秒"],
        [
            [
                a.upper(),
                *final[a]["by_seed"],
                "–".join(f"{v:.1f}" for v in final[a]["ci"]),
                "/".join(f"{v:.2f}" for v in final[a]["p50_p95_s"]),
            ]
            for a in names[3:]
        ],
    )
    text(
        536,
        "各列为 100 个初态的成功数。以初态为单位配对重采样 10,000 次，保留同一初态的三个结果。",
    )
    text(
        514,
        "三组相对共享控制器的成功率差值区间均覆盖零。区间只反映这三个已训练策略下的初态差异。",
        size=10,
    )
    section(
        466,
        "02   逐帧复验    /    "
        + demo["policy"]
        + "    初态 "
        + str(demo["result"]["seed"]),
    )
    r = demo["result"]
    text(
        431,
        f"用时 {r['steps'] * 0.02:.2f} 秒，净转 {r['deg']:.2f}°，最小掌面承载力 {r['min_N'] * 1000:.2f} mN。连续五帧达标。",
    )
    table(
        394,
        ["指尖", "接触帧", "推动帧", "推动周期", "正向功估计 μJ"],
        [
            [name, r["hit"][j], r["push"][j], r["cycles"][j], round(r["work_uJ"][j], 1)]
            for j, name in enumerate(["食指", "中指", "无名指", "小指"])
        ],
    )
    section(239, "03   通过条件与训练预算")
    for i, s in enumerate(
        [
            "每指至少 5 个有效推动帧、3 个周期，正向功估计超过 1 微焦耳。具体计算见第 3 页。",
            "掌面总法向力每个物理步均须达到 1 mN。沿用 20 ms 指尖检测，并要求穿透不超过 2 mm。",
            "末五帧净转至少 360°，角速度低于 0.5 rad/s，线速度低于 0.02 m/s，最长 150 帧。",
            "每轮各算法各训练 3 次，每次 4,096 个周期决策。PPO、SAC 学习反馈，CEM 搜索固定残差。",
            "数据    grip/contact/summary.json    ·    final/demo.json    ·    final/*.eval",
        ]
    ):
        text(204 - i * 24, s, size=10)
