# 论文 B · 价值预测更准，为什么策略没有更好？

[英文研究稿 PDF，19 页](paper.pdf) · [英文源稿](paper.md) · [中文离线报告](report.html) · [预先设计](PLAN.md) · [逐轮复审](REVIEW.md) · [成本补验方案](PROBES.md)

## 最新独立复验 · B10–B19

[中文分项结论与对比图](UPDATE.md) · [逐项预设](FOLLOWUP.md) · [固定方案对重新调优](reselection/fresh/summary.csv) · [72 种子复验](neural/repeat/summary.csv)

**原偏移负效应未在新种子上重现。** 补充 12 套独立调优和两组新评估，动态减固定在新偏移样本上为 +0.000254，区间 [−0.000126,+0.000618]。一次试跑的平均优势在再训练 15 次后接近零，主要由初始化阶段驱动。用 Adam 历史矩计算的样本权重更接近实际首步导数度量，但神经策略没有稳定超过等预算对照。

![同一更新的后续收益](durability.png)

## 原始研究 · B1–B9

**核心结果**　同一个策略、采样批次、优化器状态，分别换用八种基线。在 864 个起点中，普通回归相对分数加权有 803 次预测误差更小。仅看这 803 次，策略更新在独立仿真中胜 340 次、负 437 次、平 26 次。给每步回报差留出 ±0.0001 的观察带后，胜 90、负 148、带内 565。分支数据存在重复测量。

![同一批次上的预测误差与更新收益](mismatch.png)

## 主要比较

动态组和固定组各试四种方法，共用六个调优种子，在[冻结选择表](locked.csv)后使用 24 个新种子。每格使用紧凑型高斯策略，PPO、全回报 A2C、TRPO 各自从零训练。主面板含 64 步摆杆、自建连续力小车、接触变载伺服。下表前三行按九格等权、每步奖励统计，差值为动态减固定。其余行按所列对照。

| 检验 | 均值差 | 配对种子 95% 区间 |
|---|---:|---:|
| [原动力学](test/summary.csv) | −0.000287 | [−0.000684, +0.000083] |
| [偏移后从头训练](shift/summary.csv) | −0.000561 | [−0.000957, −0.000200] |
| [原权重直接迁移](zero.csv) | −0.000660 | [−0.001758, +0.000343] |
| [独立试跑选型对固定，单次更新](decision.csv) | +0.000195 | [+0.000124, +0.000282] |
| [早期试跑对等步数继续训练，终局](probes/summary.csv) | −0.003434 | [−0.004389, −0.002676] |
| [滞后保守门对固定](lag/summary.csv) | −0.000011 | [−0.000442, +0.000388] |

![原动力学与改变动力学的复验](effects.png)

**如何读这些结果**　通过独立试跑挑选下一次更新有局部收益。相同仿真预算下，把样本用于多训练八次的固定方案，在 24 个种子块中均胜过早期试跑。约 79% 的均值差来自额外训练收益。两个问题的试跑次数不同，[嵌套敏感性分析](nested.csv)显示每个候选用 8 次或 512 次试跑的局部优势分别为 0.000060 与 0.000195。

**适用范围**　质量最好的结果是关于选型代价的受控证据。没有证明动态方法普遍优于强基线。更换 200 步时域，[随机和确定性策略](horizon/summary.csv)的差异也未确立。初始研究使用低维策略与 18 维线性 Critic，未覆盖深度神经网络、SAC、TD3 或新 MuJoCo 任务。A 的付费观测和 C 的公平性审计在[另一份合稿](../paper_a/decision/synthesis/AC.md)中，原历史档案不计入本文样本。

## 复现

训练使用 Windows、RTX 3070 Laptop 8 GB、PyTorch 2.5.1+cu121、NumPy 2.2.6、pandas 2.3.3、Gymnasium 1.2.3。绘图使用 Matplotlib 3.10.7。排版另需 ReportLab 和 Matplotlib 的 DejaVu 字体。检查脚本从当前目录运行。保留归档时在独立工作副本执行训练，结果目录会被覆盖。

| 顺序 | 命令 | 目的 |
|---|---|---|
| 1 | `python checks.py` | A155 旧分数、手写梯度、跨折隔离和 TRPO KL |
| 2 | `python train.py pilot` | 开发，复审后再调优 |
| 3 | `python train.py tune`，`python lock.py` | 检查与原锁定表的选择是否一致 |
| 4 | `python train.py test --chunk 24`，`python analyze.py test` | 主检验 |
| 5 | `python fork.py`，`python decisions.py` | 同一优化器状态分支与独立选型 |
| 6 | `python train.py shift --chunk 24`，`python analyze.py shift`，`python zero.py` | 新动力学重训与直接迁移 |
| 7 | `python probes.py` | 等预算试跑与步长对照 |
| 8 | `python lag.py` | 不增加交互的延迟门 |
| 9 | `python horizon.py` | 200 步与官方环境对拍，需 Gymnasium |
| 10 | `python nested.py`，`python validate.py` | 事后切分已有试跑及全部权重验算 |
| 11 | `python figures.py`，`python render.py`，`python report.py` | 图、英文稿与离线汇报 |

每个主面板的完整预算为 128 次 × 128 条 × 64 步。全部 6,336 条训练路径按名义预算分配 7,356,284,928 步，含付费探针和失败后的吸收步。训练路径、评测回合、配对种子有不同统计含义。不同设备可能产生数值漂移。当前校验要求同设备重放，原始分支与注册策略不同时不应静默替换。

## 文件索引与算法

- [train.py](train.py) 实现状态、分数范数加权、轨迹残差回归、四折验证门及底层优化。普通回归、分数加权、轨迹拟合、中点构成固定组。方差、收缩、方向和否决构成动态组。
- [训练曲线](learning.png) 的 CSV 为每 16 次更新的均值。[完整消融](test/ablation.csv)、[配对差](test/differences.csv)、[分支](fork.csv)、[逐点选择](choices.csv)保留无显著和反方向结果。
- 主组权重顺序为算法、种子、方法、参数，见 train.py 常量。probes 依次为 short、early、guarded、late、scale、longer。lag 和 horizon 依次为 fixed、dynamic、lag、conservative。trace 最后一维为训练奖励、触发标记、裁切比例、当前证据、累积证据、累积不确定性。
- 方法背景包括[最优基线](https://www.jmlr.org/papers/v5/greensmith04a.html)、[整轨迹控制变量](https://proceedings.mlr.press/v100/cheng20a.html)、[经验方差最小化](https://arxiv.org/abs/2206.06827)、[基线对优化的作用](https://proceedings.mlr.press/v139/chung21a.html)及[长时域基线](https://arxiv.org/abs/2602.07078)。论文的研究重点是这些代理指标与真实更新、有限预算收益的差异。

## 补验复现索引

使用同一训练环境，在本目录分别运行。与旧阶段相同，训练应使用单独工作副本。全过程保留旧版检验，不用新数据回写旧选型。各阶段共享的轨迹只用于诊断，不计为新训练。

| 阶段 | 命令和主要证据 |
|---|---|
| B10 旧样本稳健性 | `python sensitivity.py` · [双评分面板与重抽](sensitivity/README.md) |
| B11 优势持续性 | 依次运行 `python persistence/run.py`、`python persistence/summarize.py`、`python persistence/followup.py` · [设计与结果](persistence/README.md) |
| B12 终止掩码 | `python absorbing/cart.py` · [设计](absorbing/DESIGN.md) · [结果](absorbing/summary.csv) |
| B13 神经实现 | `python check_neural.py`、`python neural.py dev` · [方案与复审](FOLLOWUP.md) |
| B14 神经锁定 | `python neural.py tune`、`python neural.py lock`、`python neural.py confirm --chunk 24` · [锁表](neural/locked.csv) |
| B15 反作用轮摆 | `python neural.py transfer --chunk 24` · [联合检验](neural/joint.csv) |
| B16 重新调优 | `python reselection/run.py train --chunk 24`、`python reselection/run.py analyze` · [重复面板](reselection/README.md) |
| B17 独立复验 | `python replicate.py train`、`python replicate.py analyze` · [72 种子结果](neural/repeat/summary.csv) |
| B18 独立评估 | `python reselection/fresh.py train`、`python reselection/fresh.py analyze` · [冻结规则](reselection/FRESH.md) · [结果](reselection/fresh/summary.csv) |
| B19 权重诊断 | `python metric_check.py`、`python verify_followup.py` · [分层汇总](metric/summary.csv) |
| 图与版式 | `python followup_figures.py`、`python render.py`、`python report.py`、`python pagecheck.py`。最后两步另需 Python Markdown、PyMuPDF、Playwright 和 Edge |

B10–B19 新增 11,248 条全预算路径，合计 11,794,382,848 个名义训练时隙。B1–B19 累计 17,584 条训练路径，19,150,667,776 个名义时隙。路径有共同随机数，主检验按种子块推断。B11 分支与 B19 重放另计。neural 目录的 trace 维度依次为更新、算法、种子、臂和六个指标（训练奖、残差平方、KL、假设收缩系数、权重距离、有效样本比）。仅 shrink 臂采用收缩系数。新图与统计表单独归档。
