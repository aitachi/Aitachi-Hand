# 接触几何与残差强化学习联合优化

[第三项研究 · 最新全外形评测与跨引擎验证](../profile/README.md)

[第二项研究与最新结果](../transfer/README.md) · [连续优化回放](../../gifs/contact_delay.gif)

[英文论文初稿 PDF](paper.pdf) · [可编辑论文](manuscript.md) · [四尺寸实测 GIF](../../gifs/geometry_transfer.gif) · [结果](summary.json) · [配对数据](paired.json) · [区间](intervals.json)

**最有证据的结论**是在当前控制权限下，把摩擦信息用于抓取前的安装位置选择，比仅交给在线策略和跟踪控制器更有效。不能据此推断所有灵巧手都满足该结论。本页记录第一项研究。第二项研究已补做异形物体与 PyBullet 运动学回放，尚未完成真机验证。英文稿未经同行评审。

![摩擦信息交叉试验](friction.png)

## 研究问题与三轮复核

首轮筛查 26 个安装平移候选。3 个训练尺寸各配 4 组摩擦，每个位置 12 次，共 312 个开发探针。对计划中的两指接触，按接触夹角 θ 构造平面摩擦阈值 tan((π−θ)/2)。312 个探针全满足简化条件，但只有 154 个满足动态支撑筛选、46 个通过严格任务。经验可行域额外要求名义关节余量超过 0.02 rad 且至少 6/12 次满足动态支撑，共 14 个位置入围。它不提供三维力闭合证明。

![经验支撑区域](screen.png)

- **首轮，联合训练。** 保留前三名与历史位置，先在第一名训练 1,280 步，再用中间策略在四个候选位置分别测试 9 个开发初态。选择得分最高的位置并继续训练 1,280 步。位置只在仿真开始前设定，执行中腕臂固定。10 个种子中 7 个保持位置 14，3 个切换至位置 1。联合 PPO 在 A 组通过 405/1,050。前 5 个种子与保持初选位置的同预算 PPO 相比仅多通过 3/525。
- **补充一，按条件选择位置。** 使用训练尺寸的探针表，根据查询直径与摩擦对候选评分。允许每次开始前重新安装。复用相同网络，A 组升至 705/1,050。A 组结果参与了后续方案设计。
- **补充二，新初态与角度跟踪。** B 组原策略 407/1,050，条件选择后 720/1,050，再加基于累计角度误差和滚动参数的行程修正后 766/1,050。配对分析见下表。相同策略收紧动作范围后，525 个配对均未改变通过判定。
- **补充三，摩擦信息交叉干预。** C 组仅替换控制器收到的参数，仿真实际摩擦不变。选择器和在线端均知真实摩擦通过 760/1,050，仅选择器知情 752/1,050，仅在线端知情 465/1,050，两端均用标称值 430/1,050。标称为 1.2 和 0.002 m。在线端包括策略与确定性跟踪项。选择结果本身仍可能间接传递摩擦信息。

![跨尺寸表现](transfer.png)

B 组横轴星号标出未训练尺寸，颜色对应严格通过率。每格 10 个策略乘 3 个初态。各行分别为滑动摩擦系数和以毫米计的滚动摩擦参数。四格 GIF 展示 A 组条件选择方案中种子 11 在标称摩擦下每个留出尺寸的第一个初态。按 25、27、29、31 mm 顺序分别旋转 363.82°、366.38°、365.26°、363.56°。其他摩擦下仍有大量失效。

## 方向 A · 联合优化和泛化

瓶盖是高 12 mm 的圆柱碰撞体，无螺纹。直径 26/28/30 mm 用于训练，25/27/29/31 mm 留出。质量 1.9 至 3.6 g，质量和直径共同变化。每轴初始坐标偏移 ±0.65 mm，观察偏差 ±0.18 mm。每个面板 7 个物体配置 × 5 组摩擦 × 3 个位置样本，共 105 个场景。训练种子共享场景，17,745 行包含平台复测和重复使用的物体，不能当作独立试验。转角必须在 360° 至 370°，极小的未转满也算失败。

| 配对差值 | 变化（百分点） | 描述性 95% 区间 |
|---|---:|---:|
| A 联合 PPO 减顺序 PPO | +0.57 | −2.86 至 +5.14 |
| B 条件位置减单一位置 | +29.81 | +22.19 至 +38.76 |
| B 额外角度跟踪 | +4.38 | 约 0 至 +9.52 |
| C 仅选择端知情减仅在线端知情 | +27.33 | +21.52 至 +32.57 |
| C 带 PPO 减无 PPO 匹配控制 | −1.90 | −5.52 至 +2.19 |

C 组的无学习跟踪基线为 78/105，全部知情的 PPO 为 760/1,050。当前未证实 PPO 优于同一反馈控制律。A 组 SAC 和 CEM 各 5 个种子，分别为 193/525 和 197/525。CEM 按回合计费，与按决策步计费的 PPO 和 SAC 不完全等价。

## 方向 B · 可复现性

两台 Linux 机器用同一组导出权重重新计算，1,050 条联合策略指标一致。Windows 与 Linux 用前 4 个共同种子，A 组有 33/420 条判定不同，B 组有 48/420 条不同。两次复核共用设计筛查表，各自编译模型、计算轨迹。该对照同时改变多项运行条件，不能归因于操作系统本身。[上一轮单瓶盖诊断](../roll2/README.md) 进一步分离了网格多边形和开环命令差异。

## 方向 C · 奖励与阶段约束

16 维观测包括物体和摩擦信息、姿态、指力与位置编号对应的三维平移量。策略每 360 ms 调整竖向、夹持和切向 3 个残差。根据最近一个周期的第二大指力最低值收缩动作，并用高度和角度误差反馈修正。启动、制动和承力不足时另加限制。原末段速度罚项与移除罚项重训对比为 204/525 和 203/525。没有稳定收益证据。

可选逐步监测器每 2 ms 检查接触、双指支撑、高度、姿态及保持阶段速度。B 组种子 11 的 105 次复测中，20 次因支撑不足中止、6 次因速度中止，76 次成功。中止计入失败。此机制不能保证物理系统遇险后安全恢复。

![配对效应](effects.png)

## 程序与数据

| 文件 | 用途 |
|---|---|
| [cg.py](../cg.py)、[cg_mechanics.py](../cg_mechanics.py) | 物体、候选位置、轨迹缓存、几何筛选与摩擦角诊断 |
| [cg_core.py](../cg_core.py)、[cg_train.py](../cg_train.py) | 相位约束、交替优化、PPO 策略与消融 |
| [cg_other.py](../cg_other.py)、[cg_eval.py](../cg_eval.py) | SAC、CEM、固定命令、逆运动学、跨平台复测 |
| [cg_refine.py](../cg_refine.py)、[cg_stress.py](../cg_stress.py) | 条件选择、角度跟踪、摩擦信息交叉试验 |
| [cg_monitor.py](../cg_monitor.py)、[monitor.json](monitor.json) | 逐步中止与判定 |
| [cg_stats.py](../cg_stats.py)、[cg_paper.py](../cg_paper.py) | 重算判据、成对统计、作图与排版 |
| [cg_render.py](../cg_render.py) | 按物理轨迹渲染四格 GIF |

文件名前缀 linux_test、windows_test、peer_test 和 extra_test 对应 A 组；extra_confirm 和 windows_confirm 对应 B 组；stress 对应 C 组。stress_sensor 表示在线端使用标称值，stress_mount 表示位置选择端使用标称值。每个 case 数组按直径、摩擦行号、初态编号排列。判据见 [bare.score](../bare.py)。原始轨迹按 [43 列格式](../bare_turn/README.md) 保存了 7 个 A 组联合策略首例、4 个条件选择首例与一个 B 组样本，其余只保存逐次指标。模型 zip、CEM npy、PPO 导出 npz 与训练日志一并提供。

## 复现

Linux 使用 Python 3.10、NumPy 2.2.6、MuJoCo 3.17.0、Stable-Baselines3 2.9.2、PyTorch 2.14.1。Windows 使用 Python 3.13 与 NumPy 2.5.4。另需 Gymnasium、Pillow、ReportLab、Matplotlib、DejaVu Sans。排版默认读取 Windows Times New Roman 和 Arial，也可通过 FONT_Book、FONT_Head 和 FONT_Small 指定兼容字体。训练和评估主要依靠 CPU，RTX 3090 用于 50,000 次种子与尺寸交叉重采样及 EGL 渲染。统计区间按固定摩擦表和初态计算，未校正多重比较。

在 hands-rl 目录的独立副本执行。生成命令会覆盖同名结果。先用归档直接复核，再按需重做训练。

```bash
python scripts/fetch_assets.py
python cg_stats.py
python -m unittest test_geometry test_roll test_bare test_air test_finger_turn test_cap
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python cg.py all
python cg_mechanics.py
for s in 11 22 33 44 55 66 77 88 99 110; do
  python cg_train.py "$s" joint
  if [ "$s" -le 55 ]; then
    for a in raw sequential reward; do python cg_train.py "$s" "$a"; done
    for a in sac cem; do python cg_other.py "$a" "$s"; done
  fi
done
python cg_eval.py linux 8 joint/10 sequential/5 raw/5 fixed/1 prior/1 ik/1 servo/1 freeze/5 phase/5 dynamic/5 reward/5
python cg_refine.py test 8 retrieve/10 ik/1 servo/1 replay/5
python cg_refine.py confirm 8 track/10 shield/5 ik/1 servo/1 replay/10 retrieve/10
python cg_stress.py
python cg_stress.py cross
python cg_monitor.py
MUJOCO_GL=egl python cg_render.py
python cg_stats.py
python cg_stats.py bootstrap
python cg_paper.py
```

第二台 Linux 复核用 `python cg.py plans` 在本地编译缓存并保留原 scan 表，再运行 `python cg_eval.py peer 8 joint/10`。Windows 同样重建计划缓存，运行 `python cg_eval.py windows 4 joint/4 ik/1`，然后在单独副本执行 `python cg_refine.py confirm 4 track/4`，将四个输出前缀 extra_confirm 改为 windows_confirm 后合并到统计目录。平台间需共享相同权重、扫描记录与选择日志，不能相互覆盖原始复核记录。
