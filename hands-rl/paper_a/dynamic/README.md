# 论文 A ｜第二次测量值得买吗？

[11 页英文论文](paper.pdf) · [全文](paper.md) · [主协议](protocol.md) · [两阶段方法](policy.py) · [补充方案](extension.md) · [历史单次测量实验](../README.md)

**在这五个仿真任务中，先判断哪些任务值得测量，比预测每一回合的刷新时机更有证据支持。** 首轮完全排除目标任务，自适应策略少买约 40% 的完整读数，净得分仍低于每次测量。第二轮加入目标任务标定后，最好的开发集方案对两类抓取关闭补偿，对其余三项始终测量并对齐方向。收益由减少费用驱动，成功率略降。独立 PPO 对比每次测量的区间跨零。尚不能宣称通用主动测量算法优于强基线。

## 研究问题与结果

动作前 8 步施加固定方向的执行器偏差，随后 8 步保持或反转，之后移除。任务为 Navigation、Hopper、Grasp、Grasp Cycle、Walker。每个策略共享 128 个配对初态，覆盖符号、幅值、反转共 8 种组合。每次完整测量收费 0.01，每次低成本标量信号收费 0.002。净分为成功指标扣费后乘 100，不能当作成功率。第二次机会仅向存活回合收费。

| 方案 | 主实验成功率 | 每回合完整测量 | 主实验净分 | 独立 PPO 净分 |
|---|---:|---:|---:|---:|
| 拒绝先验且不测 RR | 56.863% | 0 | 56.863 | 84.250 |
| 每次原始读数 MM | 58.597% | 1.904 | 56.693 | 87.916 |
| 每次测量并降噪 DD | 58.528% | 1.903 | 56.625 | 88.072 |
| 跨任务自适应 | 58.159% | 1.142 | 56.636 | 87.467 |
| 首次测量后按廉价信号换向 AS | 58.438% | 1.000 | 57.257 | 88.290 |
| 第 11 轮入选方案 | 58.431% | 1.103 | 57.328 | 88.388 |
| 第 20 轮动态刷新 | 58.325% | 0.838 | 57.386 | 88.334 |

![各任务配对区间，参照 DD](effects.png)

- **原始主假设未通过。** 跨任务相对 MM 为 −0.057 个百分点，95% 配对区间 [−0.245,+0.131]，单侧 p=0.745。成功率下降 0.438 个百分点。主实验和复验对 MM 的净分、成功率均通过预设 ±2 个百分点等效性检验。这个界值允许小幅下降。
- **标定改变了问题。** 每项用另外 3 个 PPO 模型的 384 个配对初态。如果 DD 相对 RR 的净收益均值加一个种子标准误仍为负，就停用测量。该启发式筛掉两类抓取。其余任务首次用轴间收缩，第二次根据两次向量均值的符号对齐再平均。对 MM 主实验 +0.635 [0.311,0.958]，独立 PPO +0.472 [−0.097,1.041]。主实验挽回 722 次成功，同时丢掉 775 次。相对同标定条件的固定路径选择器仅 +0.079 [−0.303,0.462]。
- **拆分贡献。** 全任务使用对齐融合 VT 相对 MM 为 −0.062，筛除低收益任务贡献 +0.697。控制测量次数、加工方式、先导信号费用后，第 20 轮的刷新时机相对随机安排仅 +0.043 [−0.110,0.195]，复验 +0.035 [−0.395,0.465]。删去两类抓取，入选方案相对 MM 的均值变负。SAC、TD3、A2C 分别平均仍不及 RR。
- **成本与失效。** 若只计标定读数，五任务等权部署需约 5,750 回合才摊平相对 MM 的费用。每条标定轨迹再计 1 个成功单位则需 610,742 回合，尚未计入开发和训练。原 PPO 在双倍噪声、+0.08 偏移、25% 丢读、滞后一窗下，入选方案相对 MM 为 +0.817、+0.737、+0.551、−0.778，四个区间均跨零。延迟使第一次读数为零，第二次只能拿到旧值，不能可靠判断换向。

![各算法各任务相对每次降噪的差异](transfer.png)

## 两轮各 20 次优化

[首轮方案](rounds.md) · [400 条内层结果](development.csv) · [首轮记录](rounds.csv) · [第二轮规则](refinement.md) · [逐轮记录](refinements.csv) · [主实验逐轮回放](test_iterations.csv) · [独立回放](confirm_iterations.csv)

1. 首轮训练两阶段信息价值估计器。末步预测各操作的成功收益并扣除购置费，首步用配对分支的延续结果回推。对比岭回归、阻尼牛顿交叉熵、符号不确定性否决、分组双估计、交叉拟合、熵平滑、KL 偏置和特征、目标、得分多重裁切。按外层任务完全排除、内层留一任务选择。五项依次选出第 13、1、3、9、1 轮。否决和复杂组合没有全面胜出。估计误差的条件界见论文第 2 节，未获得实测覆盖保证。
2. 完整主实验评分后再执行第二轮。对比均值池化、按方差收缩、硬换向、后验衰减、按任务筛选和第二阶段刷新。四次邻域搜索把阈值从 0.50 调到 0.75、0.875、0.875、0.875。第 11 轮开发集净分 86.515，最终锁定。第 20 轮主实验分数更高也未改选。两轮均为分配和处理层实验，使用共享反事实轨迹，不能计作 40 轮独立重训。

![两轮优化结果](iterations.png)

## 复现与审计

主实验 5 算法 × 5 任务 × 10 个训练种子，共 145,982,720 步。PPO 3101–3110 沿用历史完整权重，SAC、TD3、TRPO、A2C 重训 200 个。新 PPO 3301–3310 共 50 个模型、29,327,360 步。另有标定及开发模型 65 个。GPU 分片为本机 10、wen01 40、wen02 和 wen03 各 25，CPU 承担其余新训练与统一重放。以 10 个共享种子均值为统计单位。算法交互预算按原任务分配，训练设备、软件构建和耗时不同。独立复验只覆盖 PPO，所有结果限于仿真。

[主清单](test_manifest.csv) · [复验清单](confirm_manifest.csv) · [主检验](test_intervals.csv) · [第二轮检验](test_refined_intervals.csv) · [复验检验](confirm_refined_intervals.csv) · [机制](mechanisms.csv) · [成本](cost_frontier.csv) · [删组敏感性](influence.csv) · [文件校验](SHA256SUMS)

从本目录复算。Python 3.13，NumPy、SciPy、Matplotlib、ReportLab。权重核验还需父目录两个历史归档。Git 工作区请保持 LF，数值库和字体版本会影响尾数及渲染。

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
sha256sum -c SHA256SUMS
python checks.py
python sweep.py
python audit.py test
python refine.py select
python audit.py confirm
python refine.py test confirm
python sensor.py evaluate
python mechanism.py
python figures.py
python render.py
```

重新模拟需将 [control 固定版本](https://github.com/aitachi/Reinforcement-Learning-Policy/tree/a4c9d3c8ed2b784c6dc992ba3330f48c22fed5a8/control) 的绝对路径加入 PYTHONPATH。使用支持 CUDA Graph 的 PyTorch，评分环境为 Linux CPU PyTorch 2.15.0。以下示例从本目录启动，在空工作目录 W 重放。原始权重均为数值数组。重训时跳过解压 weights 系列，先运行注释中的训练命令。跨设备重训不保证逐位相同，需在独立副本中生成新清单。

```bash
A="$PWD"
W="$(mktemp -d)"
mkdir "$W/a145" "$W/a146"
tar xzf "$A/../actors145.tgz" -C "$W/a145"
tar xzf "$A/../replica_weights.tgz" -C "$W/a145"
cd "$W/a146"
for f in "$A"/weights*.tgz; do tar xzf "$f"; done
# python "$A/verify_graph.py"
# python "$A/full.py" cpu 0 1
# python "$A/full.py" gpu 0 1
# python "$A/confirm.py" 0 1
for s in cal dev test repeat; do python "$A/branches.py" "$s" 0 1; done
for s in dev test confirm; do
  python "$A/data.py" episodes "$s"
  python "$A/estimator.py" simulate 0 1 "$s"
  python "$A/estimator.py" pack . "$s"
done
python "$A/sensor.py" simulate 0 1
python "$A/sensor.py" pack .
python "$A/sensor.py" fusion 0 1
for s in noisy offset drop stale; do python "$A/estimator.py" pack . "$s"; done
```

原始主假设、首轮锁定、补充搜索代码和独立复验前的二次锁定分别见 e5425f9、aaaf174、0289215、91ac930。内部记录未经过外部预注册。真实传感器延迟、跨实验室复现、全新任务族和真机均缺失。
