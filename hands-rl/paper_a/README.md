# 论文 A ｜ 在相同测量预算下，应该测哪些回合？

**[A171 · 强化学习何时会为环境信息支付过高成本？](decision/synthesis/paper.pdf)** · [33 轮研究](decision/synthesis/README.md) · [中文报告](decision/synthesis/report.html) · Ant 四组中三组的本地校准在线均值和尾部均高于来源规则，使用 200 次仍未收回校准费。重排最差一成轨迹后，12 个在线尾部比较中有 6 个由正转负。

**[A167 · SAC 信号先验复验](decision/prior_sac/README.md)** · [论文 B](decision/paperB.pdf) · 先验增强了策略惩罚的效果，联合方案在 20 组配对中仍全部落后于信号规则。

**[A166 · SAC 四组消融](decision/factorial/README.md)** · [论文 B](decision/paperB.pdf) · 策略惩罚提高 0.10948，追加奖励修正提高 0.00864，未证实超加性协同。

**[A165 · 未知动力学下的主动测量](decision/paperA.pdf)** · [20 轮复审与复算](decision/joint/README.md) · PPO、SAC、TD3 的平均与尾部回报均优于各自神经网络基线，仍低于标称解析规则。

**[A161–A164 · 延迟测量和等预算补验](decision/supplement/README.md)** · [可检索报告](decision/report.html) · 到达时刻预测在单一模型中提高平均收益。11 个任务的等预算对照未证实替换候选有稳定收益。

**[论文 B · 面向动作决策的价值学习](decision/paperB.pdf)** · [A · 主动感知](decision/paperA.pdf) · [C · 公平性审计](decision/paperC.pdf) · [20 轮复审](decision/README.md) · [离线汇报](decision/report.html)。六项预设比较两项正向。新增任务对 MSE 的收益来自排队控制，开发任务输给分任务调好的固定模型。

**[论文 A · DVA-RL](dva/paper.pdf)** · [离线汇报](dva/report.html) · [历史成果分级](dva/history.md) · [16 组消融和 51 次新训练](dva/README.md)。测量时机偏好反转时，购买仍可能亏损。配平后未证实协同收益，Hopper 追加复验未确认优势。

**[论文 A · 动作后悔值和迁移拒绝](regret/paper.pdf)** · [离线报告](regret/report.html) · [27 次深度训练和历史发现评估](regret/README.md)。驱动仿真首批未通过优越性检验，独立复验达到微小正收益。Fetch 回退与固定晚测持平。

**[论文 A · 读数有效期预测更准，控制就更好吗？](expiry/paper.pdf)** · [离线汇报](expiry/report.html) · [20 轮复审与五任务结果](expiry/README.md)。有效性预测改善，主检验未超过同预算贪心。Walker 短程迁移有正增益，Fetch 出现负迁移，ORCA 六角盖仍未成功。

**[论文 A · 何时值得等一等？](timing/paper.pdf)** · [离线汇报](timing/report.html) · [20 轮复审与数据](timing/README.md)。附加偏置突变使早晚测量的优先顺序反转。联合策略比固定早测节省 83.31% 的读数，净分仍比同预算贪心低 0.0128 分。

**固定增强与动态正则** [离线汇报](evidence/report.html) · [论文](evidence/paper.pdf) · [264 次原生训练与控制实验](evidence/README.md)。同配置固定对照吸收了大部分收益，Walker 的优势未获确认。

**价值基线和跨任务验证** [离线完整汇报](substitute/report.html) · [论文](substitute/paper.pdf) · [复验](substitute/README.md)。组合方案优于普通岭回归，但自适应权重没有胜过固定增强拟合。

**反馈与算法贡献** [12 页论文](paired/paper.pdf) · [逐轮复审、消融与跨任务验证](paired/README.md)。同一校准流上通过 13 → 21 组，PPO 1/8、A2C 4/8、TRPO 0/8。价值基线与测量策略分开验证。

**测量时机和次数** [19 页英文论文](frontier/paper.pdf) · [20 轮复审与五算法对照](frontier/README.md)。通过 13/40 组，主要收益来自按条件选择测量策略。8 步的 SAC 结果部分推广到 TD3。

**长延迟联合约束** [16 页英文论文](triage/paper.pdf) · [20 轮复审及 SAC 独立补测](triage/README.md)。四项联合筛选通过 3/40 组，12 步仅补测中的低负载 SAC 通过。

**二次测量与尾部风险** [16 页英文论文](recheck/paper.pdf) · [20 轮复审与联合保证](recheck/README.md)。即时送达的主试验改善 PPO 和 A2C，长延迟与六角盖仍未解决。

**条件上界与成功率约束** [14 页英文论文](bound/paper.pdf) · [20 轮复审和多关节实验](bound/README.md)。总体净收益和成功率改善，PPO 和 A2C 成功率仍下降。

**接触与突变实验** [中文分析和 20 轮复审](contact_value/README.md) · [13 页论文](contact_value/paper.pdf)。净收益与任务成功率变化方向相反，接触后跳过的读数仍被低估。

**前期延迟实验** [20 轮复审与独立验证](sequential/README.md) · [12 页英文论文](sequential/paper.pdf)。测量对象的选择和购买总量对净收益产生相反影响。

**后续研究** [第二次测量值得买吗？](dynamic/README.md) · [11 页论文](dynamic/paper.pdf)。五算法完整预算对比、两轮各 20 次优化与独立 PPO 复验。以下保留原单次测量研究。

[独立英文论文 PDF](paper.pdf) · [英文原稿](paper.md) · [主试验约定](protocol.md) · [独立复验约定](replication.md) · [逐种子检验](tests.json) · [复验检验](replication_tests.json)

**结论限于仿真。** 按信号分配有限读数，两批完整预算 PPO 均优于等量随机分配。优势来自 Hopper 和 Walker。每次都买读数的净得分仍高于自适应方案，首要优效假设未通过。未证明固定先验可以普遍代替精确测量。研究稿未经同行评审。

![两批 PPO 的等预算比较与每次测量比较](effects.png)

## 1　预先约定的比较和独立复验

两批各含 10 个训练种子、5 个任务、每任务每种子 128 个配对初态。分数为成功概率减去测量和先导读数费用后乘 100。区间按种子、任务内配对初态两级重采样，任务和扰动分层等权固定。

| 指标 | 首批 3101–3110 | 独立复验 3201–3210 |
|---|---:|---:|
| 自适应原始成功率 | 86.86% | 87.20% |
| 请求率 | 87.19% | 87.55% |
| 自适应净得分 | 85.79 | 86.13 |
| 等量随机净得分 | 84.38 | 84.43 |
| 每次测量净得分 | 86.39 | 86.80 |
| 相对等量随机，百分点及 95% 区间 | +1.41 [0.70, 2.13] | +1.70 [0.72, 2.50] |
| 相对每次测量，百分点及 95% 区间 | −0.60 [−1.87, 0.60] | −0.67 [−2.15, 0.49] |

首批要求同时优于固定先验、拒绝先验和每次测量，单侧交并检验 p=0.8202。观察首批结果后，另行锁定复验的唯一方向性假设。复验对等量随机的单侧配对 t 检验 p=0.00247，枚举符号翻转单侧 p=0.00586。复验使用独立训练种子和初态，复用原标定，不属于独立实验室复现。两份约定均为内部 Git 记录，未做外部预注册。

Hopper 的等量增益从 2.61 变为 1.42，Walker 从 4.44 变为 7.06 个百分点。导航、抓取和循环抓取两批都全部请求，等量对照必然相同。[逐任务逐种子分解](allocation.csv)检验了这一点。每个任务和种子内，等量随机取相同大小子集的精确期望作基线。它使用相同的免测后备动作，属于事后匹配对照，无法提供在线硬预算保证。

## 2　选择器和理论边界

冻结连续动作策略。先导信号为每个执行器偏置的均值加标准差 0.14 的独立噪声。用 −0.10、0、0.10 划成四档，估计下列三个选择的条件成功率，扣除请求费后取最大值。只在回合开始选择一次。

- **保留先验 P**　前 16 步补偿 +0.12。
- **拒绝先验 R**　不补偿偏置，继续执行原策略。
- **主动测量 M**　申请执行器向量读数，限幅 ±0.30。丢包或等待时补偿为零。收费按请求次数计算。

每个目标任务都从标定中排除。其余四任务各用三个单独训练的 PPO 种子 3001–3003，只看小偏置的正负两档。每次拟合使用 768 个配对条件。真实偏置不直接进入网络或选择器，模拟先导信号仍然假设可以取得含噪观测。主价格下 P、R、M 使用率分别为 0%、12.81%、87.19%。主结果无法证明三者都必要。去掉拒绝选项后首批净得分反而升至 86.16。

**净收益分解**　相对最佳固定方案的收益等于分档可获得的收益上限 J，减去跨任务估计损失 L、先导读数费用 h 及每次部署分摊的新增标定成本 F/H。误差上界取同一档中任意两个动作的相对收益从源域估计到目标域的最大变化。其推导见论文第 1、2 节。目标域误差无法事前直接获得，观察值只作事后诊断。

首批 J=0.462、L=0.865、h=0.200 个百分点，尚未分摊标定就已净亏 0.603 个百分点。每次请求收 0.01，先导收 0.002，单位均为一次成功的价值。标定按 2,304 次模拟计费，未包含基础训练。所有收费为假设值，未在传感器上实测。

![不同价格下的收益与迁移损失](costs.png)

[六种传感条件与五档价格](results.csv) · [分布偏移](shifts.csv) · [条件价值与决策](routes.csv) · [校准摊销](amortization.csv) · [迁移误差](transport.csv) · [收益分解](decomposition.csv) · [删源任务和最坏后悔值](stress.csv)

## 3　等动作权限、等效性和负迁移

![等效性和时机对照](timing.png)

各组物理动作限幅、策略权重及扰动相同。精确补偿对照为仿真代数消除。首批固定先验相对精确补偿的成功率差为 −12.17 个百分点，90% 区间 [−13.60, −10.74]，超出预设 ±2 个百分点的 TOST 等效界限。复验差 −11.64，区间 [−13.36, −9.92]。接近饱和的局部任务不能代表全部场景。

前八步和后八步分别开放八个准确补偿位置，原始差值两批为 +1.30 和 +1.06 个百分点。补充对照在两个窗口始终允许相同补偿通道，无精确读数时改用固定先验，两批差值为 +4.05 和 +2.09，第二批 90% 区间跨零。提前终止会改变实际暴露步数。相同晚期动作序列的重复组只检验实现一致性，未识别信息早到本身的独立因果效应。

[时机与等效性](timing.csv) · [全窗口对照](windows.csv) · [任务分层](slices.csv) · [复验小预算标定](replication_tasks.csv)

## 4　真实关节模型的独立压力测试

MuJoCo 中使用 26 mm 瓶盖、10 份既有策略、3 个新定位起点、两档质量、两档滑动系数和四档滚动参数。比较姿态 14 与 0，并复算旧规则在 2.6 mm 分界选择姿态的结果。该实验检验材料规则，未把执行器偏置选择器直接部署到 ORCA。

| 外形 | 姿态 14 | 姿态 0 | 材料规则 | 材料规则触及 6 N |
|---|---:|---:|---:|---:|
| 圆柱 | 119/480 | 53/480 | 172/480 | 89/480 |
| 轻微椭圆 | 0/480 | 31/480 | 0/480 | 54/480 |
| 六角 | 0/480 | 0/480 | 0/480 | 0/480 |

首次批次存在质量缓存复用风险，整批剔除。改成独立进程、清除模型缓存并断言缩放前后质量后重跑 2,880 条，两个条件块改变。最终仅保留[修正原始轨迹摘要](hand145b.json)和[按策略统计](physical.csv)。最高力达 21.15 N，六角全部有失载。未经真机验证，不应据此驱动硬件。

## 5　复算与复现

共纳入 315 个唯一训练任务，70,729,728 步，含 15 个标定 PPO、100 个正式评估 PPO、200 个短预算策略。五种算法按相同干预测试，SAC、TD3、TRPO、A2C 每项只有 16,384 步，不作完整预算算法排名。历史 300 项及错误 KL 记录均未纳入。315 × 128 × 13 = 524,160 个分支回合，包含重复对照，统计单位为训练种子。

本机和 wen01、02、03 使用 CPU 与 CUDA 分片。wen02 传输中断，相关 45 个键在 wen01 用同样配置重新训练，只有后者进入归档。评分统一在 wen01 的单线程 CPU、PyTorch 2.15.0+cu132 环境进行。首次拼接推理因首动作未逐位一致被弃用，最终各分支固定 128 行分块。额外窗口实验保留原向量批量以对齐初始随机数，逐行验证两个锚点的成功标签和时长。

在本目录，Python 3.11 以上及 NumPy、SciPy、Matplotlib、ReportLab 可复算，无需 CUDA。权重档案仅含数值数组及元数据，校验逐文件 SHA256。每次复算都应关闭 Python 的优化模式以保留断言。

```bash
python check.py
python analyze.py
python diagnostics.py
python decompose.py
python stress.py
python replication.py
python allocation.py
python audit_windows.py
python audit_hand.py
python plot.py
python render.py
```

[首批权重](actors145.tgz) · [复验权重](replica_weights.tgz) · [首批清单](manifest.csv) · [复验清单](replication_manifest.csv) · [配对记录](paired.npz) · [复验记录](replication.npz) · [补充窗口](windows.npz) · [ORCA 计划和策略](inputs.tgz)

重新训练和重放使用 [Reinforcement-Learning-Policy 的 control 目录](https://github.com/aitachi/Reinforcement-Learning-Policy/tree/a4c9d3c/control)，提交 a4c9d3c8ed2b784c6dc992ba3330f48c22fed5a8。将 control 的绝对路径加入 PYTHONPATH，安装匹配的 PyTorch，在空工作目录运行以下 Bash 命令。A 指向本论文目录。可改成按分片分别并行。独立复验使用 fresh 子目录，首次评分前不要加入其他权重。只做重放时可在空目录解压两份权重包，分别在根目录与 fresh 执行 score.py 0 1。

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python "$A/fit.py" cpu 0 1
python "$A/fit.py" gpu 0 1
for i in 0 1 2; do python "$A/calibrate.py" "$i"; done
python "$A/score.py" 0 1
mkdir fresh
for i in {0..9}; do (cd fresh && python "$A/replicate.py" "$i"); done
for i in {0..4}; do python "$A/windows.py" "$i"; done
```

在工作目录通过 Python 导入 analyze，设置其 D 为当前工作目录的 Path 后调用 pack()，可生成初始配对档案。复验与窗口脚本接受相应的 out 和 window 路径。需要重训时请在独立副本中配套更新权重包和清单，跨构建不能保证逐位相同。ORCA 复算应在独立 hands-rl 工作副本中按需从 hands-rl 根目录解压 paper_a/inputs.tgz（包内已含 geometry 路径），设置 PYTHONPATH 包含 hands-rl 并执行 python paper_a/hand.py。使用 MuJoCo 3.17.0，必须保留姿态和策略文件的目录结构。
