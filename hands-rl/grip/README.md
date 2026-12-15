# 掌心旋转 · 高摩擦复验

[两页实验报告](report.pdf) · [汇总数据](metrics.json) · [控制器和逐回合证据](strict/)

![摩擦系数 1.2 的首个测试回合](../../gifs/coin_grip.gif)

录像为 Linux 上 CEM 训练种子 11 的第一个测试初态 30000。2.96 秒净转 363.20° 并停稳。右侧只在渲染时隐藏手指。播放速度为实际时间的 1/2。

掌面及硬币滑动摩擦系数固定为 1.20，指尖 1.25。硬币保持原自由关节、尺寸和密度，手指控制频率 50 Hz，每步关节命令变化上限 0.15 rad。先搜索压紧和释放时序，再对每帧目标细化。7、8、9 帧周期在 32 个开发初态上分别通过 4、10、0 次，选 8 帧。三组都使用同一套经 CEM 优化的初始动作。PPO 和 SAC 学习按观测调整六个残差，CEM 搜索固定残差，比较的是这三种优化方式在共享控制器上的效果。

每种算法用 11、22、33 三个训练种子，每个种子训练 4096 个周期决策。真实控制帧数和墙钟时间见各 .train 文件。训练奖励按掌坐标系的有符号进度，惩罚逆转、离掌、漂移、穿透、控制突变和失败，对及时完成并停稳加分。初版训练上限 6 秒，改进版训练上限 3 秒。两轮分别复用 20000–20099、30000–30099 号测试初态。不能将 300 回合解释为 300 个独立初态。

| 改进版 | 3 秒成功数，按训练种子 | 3 秒达标 | 加严至全程有支撑 | 延长至 6 秒 |
|---|---|---:|---:|---:|
| 共享动作，无残差 | 单次 35 | 35/100 | 25/100 | 66/100 |
| PPO | 40 / 41 / 44 | 125/300 | 93/300 | 204/300 |
| SAC | 2 / 0 / 9 | 11/300 | 2/300 | 227/300 |
| CEM | 51 / 48 / 56 | 155/300 | 79/300 | 227/300 |

主判据与 V2 一致。顺时针净转满 360°，末尾连续 5 帧有支撑、角速度模小于 0.5 rad/s 且线速度模小于 0.02 m/s，累计至少 5 帧有指尖接触。连续 3 帧无支撑、漂移超过 22 mm、穿透超过 2 mm、倾斜超限或单帧转角超过 0.6 rad 等均失败。加严列要求从开始到成功每个 20 ms 采样帧都有掌面接触。6 秒列取同一策略继续运行的结果，主指标仍以第 150 帧为截止点。

初版三组均未在 3 秒内达标。额外反馈 CEM 又用 40 代、每代 40 个候选、每候选 6 个初态学习位置补偿，在全新的 40000–40199 号初态上通过 117/200，全程有支撑 63/200。此项有额外预算，单独报告。

**稳定性限制**　Linux 上同一 CEM 种子 11 重放 100 个初态逐项一致。加倍初态扰动仅 20/100，静置后将物理步长从 2 ms 减至 1 ms 仅 35/100。Windows 同样通过 51/100，逐项与 Linux 一致 86/100。未进行真机材料标定和实物验证。

## 复验

在 hands-rl 目录使用独立环境。按 coin_v2/requirements.txt 安装 MuJoCo 3.17.0，再安装 stable-baselines3==2.9.2 和 PyTorch（实验为 2.14.1+cu126，训练使用 CPU）。运行资源脚本准备 ORCA v2 模型。仅加载可信来源的模型文件。

```bash
python scripts/fetch_assets.py
python audit_grip.py
GRIP_FAST=1 python grip_train.py cem 11 --eval
MUJOCO_GL=egl python render_coin.py --high
```

以下命令会重建相应输出，请在独立副本运行。搜索阶段依次执行 high_grip.py、high_grip.py --fast、select_grip.py、refine_grip.py、tune_cycle.py 7/8/9、tune_cycle.py select，搜索日志分别重定向到 grip 下的 pilot.jsonl、fast.jsonl、refine.jsonl、tune7.jsonl、tune8.jsonl、tune9.jsonl。反馈试验运行 grip_feedback.py。完整对照使用以下命令。

```bash
for mode in 0 1; do
  export GRIP_FAST=$mode
  python grip_train.py prior 0
  for alg in ppo sac cem; do
    for seed in 11 22 33; do python grip_train.py "$alg" "$seed"; done
  done
done
python grip_verify.py
python audit_grip.py
REPORT_FONT=/path/to/chinese.ttf python report_grip.py
```

报告生成需要 ReportLab。原始轨迹统计在 .eval 文件，训练策略在 .zip 和 cem_*.json。
