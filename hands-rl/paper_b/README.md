# 论文 B · 价值预测更准，为什么策略没有更好？

[英文研究稿 PDF，12 页](paper.pdf) · [英文源稿](paper.md) · [中文离线报告](report.html) · [预先设计](PLAN.md) · [逐轮复审](REVIEW.md) · [成本补验方案](PROBES.md)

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

**适用范围**　质量最好的结果是关于选型代价的受控证据。没有证明动态方法普遍优于强基线。更换 200 步时域，[随机和确定性策略](horizon/summary.csv)的差异也未确立。全部训练使用低维策略与 18 维线性 Critic，未覆盖深度神经网络、SAC、TD3 或新 MuJoCo 任务。A 的付费观测和 C 的公平性审计在[另一份合稿](../paper_a/decision/synthesis/AC.md)中，原历史档案不计入本文样本。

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
