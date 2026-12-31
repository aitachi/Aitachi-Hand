# A161–A164 ｜ 论文补验与复现

本次从 A160 的 7bce5c6 出发。四份本地方案分别在对应模拟前固定。后续实验受前一项结果启发，分别控制各自的多重比较，不合并为一次全局预注册。A161 在本机 GPU 上从头拟合，A162–164 是独立随机流的固定机制仿真，不计为神经网络训练。

## 数据与方法

| 方案 | 训练或复验对象 | 原始数据 | 统计 |
|---|---|---|---|
| [A161](plan.md) | 11 个任务，每个 128 组，每组两个独立拟合预算和五个共享候选 | [逐种子](blocks.csv) | [六项主检验](primary.csv) · [任务分解](tasks.csv) · [延迟](delay.csv) |
| [A162](lag_plan.md) | 已知模型的延迟价值，裁剪与不裁剪，四档延迟 | [逐块](lag_blocks.csv) | [九项检验](lag_tests.csv) · [全部均值](lag_summary.csv) |
| [A163](stress_plan.md) | 噪声尺度失配与 64 个近期校准样本 | [逐块](stress_blocks.csv) | [六项检验及名义工况](stress.csv) |
| [A164](gate_plan.md) | 用观测残差检验是否应当重新校准 | [逐块](gate_blocks.csv) | [五项检验](gate.csv) |

A161 对照的菜单各含三个固定正则 .02、.00002、.002。最后一个位置分别加入按验证 MSE 选出的策略、以及加入决策评分和保护规则的策略。按独立的 512 条验证轨迹均值取最优，同分按菜单顺序优先固定模型。两菜单复用三个共同候选和共同噪声，实际执行五个候选。每一方法按四个付费，配对比较不把复用数据计作独立种子。每个候选的 final test 用 2,048 条新轨迹。每个任务种子有两档独立拟合，共 2,816 组拟合数据。主分析各组内任务等权，再按 128 个重复做配对检验。每个实验族采用双侧 t 区间和 Bonferroni 校正。bootstrap 是逐组重抽整个重复的探索性结果，不是额外的训练。

primary.csv 的 contrast 0、1、2 分别为替换第四个候选、改变预算分配、全预算直接替换规则。tasks.csv 的 flip 是相同初态和创新噪声下动作序列的不同率，包含早期动作改变引起的状态分叉。它与 A160 的系数变化率不同。任务回报不可直接按比例解读。

## 审计与纠错

初次延迟表 [invalid_delay.csv](invalid_delay.csv) 已作废。最初的延迟分支在裁剪后计算平方损失，造成完全不测策略虚增 0.00225 分。改为让同一物理转移函数先按原公式计算价格为零的得分，当前下单另扣费。重用相同种子重算，1,408 条零延迟记录、所有选模索引和购买次数不变。原 blocks 的 SHA256 为 e2b3b53f69a58b0d083986b63ca51615bc2d7bf394046ca0abdc6bf32e9040ac，修正后为 2962294a8523c9a0959d1a5a90bb514ce6d5f90c74e822f9d66f185859308c79。

[文件索引](files.csv)、[分组](areas.csv)、[文稿标题](reports.csv) 与 [原始校验诊断](checksums.csv) 固定到两仓库版本。2,863 条直接匹配，23 条转换 CRLF 后匹配，9 条最后一行 CRLF 后匹配。读取全部 Git 对象，检查 CSV 列数、JSON 语法、NPZ 压缩包 CRC 和 Markdown 标题。索引中的 indexed 只表示纳入快照。没有逐条复做所有历史实验或逐句审核全部文稿。具体阶段的解释见 [历史证据分级](../../dva/history.md) 和 [本轮总报告](../report.html)。

## 复算顺序

在 decision 目录运行，训练前复制到独立工作目录，避免覆盖已有数据。使用原 CUDA PyTorch、NumPy、SciPy 环境。保持本地 UTF-8 模式，文稿依赖见 [复现指南](../reproduce.md)。

```sh
python supplement/archive.py
python supplement/run.py
python supplement/analyze.py
python supplement/lag.py
python supplement/stress.py
python supplement/gate.py
python supplement/check.py
python supplement/plots.py
python build.py
```

只复算已保存的统计可直接运行 check.py。报告原稿为 paperA.md、paperB.md、paperC.md，保留 A160 原始主检验。A162 精度购买只改变一次扰动的标准差，不等同于完整部分可观察决策过程。A163 与 A164 使用同一校准和部署分布，报告校准转移数但未把它折算为货币。需在单独任务上检验尺度随时间变化、相关噪声及校准延迟。

## 下一阶段设计，尚未执行

- A 在独立的隐状态传感器和执行器仿真中交叉测试突变、渐变与 0、1、3、6 步延迟。计入采样成本，同时检验平均净收益优效和最差一成回报非劣效。非劣界需在看测试数据前按任务损失确定。
- B 在 Walker2d、Hopper、Ant 中按 PPO、SAC、TD3 分层，正交改变价值损失和验证预算。每格先规划 30 个配对训练种子，再用独立先导方差估算正式样本量。冻结调参后留出任务族检验迁移。
- C 在两套独立代码中冻结基线、调参预算和工况权重，按任务族和种子分层重采样，同时报告统一基线与按条件更换基线的结果。
