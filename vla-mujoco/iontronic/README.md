# 离电式压力传感器策略预训练与全参数 SFT

本模块提供离线训练入口。预训练学习五指压力的时序表示，SFT 从预训练检查点接续，使用示范的 17 轴关节增量监督整套策略。网络开关、串口和执行器均不参与此流程。Qwen 3.8 Max 提供的是合成场景参数与日志样例。

[验证报告](REPORT.zh.md) · [合成采样 CSV](examples/generated/synthetic_pressure_acquisition.csv) · [合成训练窗口](examples/generated/synthetic_windows.jsonl) · [示例日志](examples/generated/synthetic_training_log.csv) · [示例损失曲线](examples/generated/synthetic_loss.png)

## 采集数据契约

训练入口读取 JSONL，每行是一个同步窗口。采集程序负责保存原始 ADC、时钟和操作者动作，再按下表导出窗口。示例校准仅用于合成数据。真机输入需用自己的变送电路、可追溯加载标定和实际关节映射。

| 字段 | 数据契约 |
| --- | --- |
| `data_kind` | `hardware_capture` 或 `synthetic_example`，须与校准文件一致 |
| `capture_id`, `episode_id`, `object_id`, `window_id` | 采集会话、试次、物体、窗口标识。前三项各自按组切分，窗口 ID 全局唯一 |
| `split`, `intent` | `train`、`validation`、`test`。意图 0 为轻握，1 为稳握 |
| `time_s`, `adc`, `observed` | 12 个时间戳与 12×5 ADC 和有效位。按拇指、食指、中指、无名指、小指排列 |
| `next_time_s`, `next_adc`, `next_observed` | 窗口后一帧，只作为压力预测目标。连续间隔与校准周期的偏差须在 ±20% 内 |
| `qpos_rad`, `action_delta_rad` | 窗口末帧关节姿态与该决策的示范角增量。两个向量均采用校准中列出的 17 轴次序，单位 rad。预训练允许省略动作，SFT 要求动作标签 |

校准文件包含 `channels`、`joint_names`、`zero_adc`、`kpa_per_adc`、`adc_max`、`period_ms` 和 `data_kind`。压力按 `max((ADC − 零点) × 增益, 0)` 转为 kPa。缺失与 ADC 两端饱和被屏蔽。该转换假定局部线性。离电材料的迟滞、温度、长期漂移及跨批差异需要使用实物采集记录估计。kPa 表示单位面积压力。没有接触面积标定时，不能把压力直接换算为牛顿。

## 训练与留出评估

- 预训练使用 GRU 编码五指压力和有效位。目标为遮蔽点重建及下一帧压力预测。每个通道使用训练集的有效样本计算 `log1p(kPa)` 均值与标准差。
- SFT 加载匹配校准和网络宽度的预训练检查点，沿用其归一化。损失为 17 轴示范动作的 Smooth L1，加 0.15 倍压力辅助损失。AdamW 接收全部模型参数。连续动作标签与现有触觉实验的三档分类任务各有独立数据契约。
- 捕获会话、试次和物体都须按组切分。检查点记录预训练分组签名，防止预训练数据进入 SFT 的留出组。每个真实执行阶段按验证目标选择最佳轮次，选定后只评测一次测试集，写出日志、SHA-256、最佳权重与测试误差。此处的离线误差衡量动作拟合，闭环握持成功率需独立测量。

## 运行

在 `vla-mujoco` 目录安装 [依赖](requirements.txt)。Python 3.11 或更新版本可运行以下命令。默认模式等同于 `--dry-run`，仅在 CPU 验证数据与前向计算。

```sh
python -m pip install -r iontronic/requirements.txt
python -m iontronic.generate_examples --design iontronic/examples/qwen_synthetic_design.json --out iontronic/examples/generated
python -m unittest -v iontronic.test_pipeline

data=iontronic/examples/generated/synthetic_windows.jsonl
cal=iontronic/examples/generated/calibration.json
python -m iontronic.train --stage pretrain --data "$data" --calibration "$cal" --dry-run
python -m iontronic.train --stage sft --data "$data" --calibration "$cal" --dry-run
```

正式训练命令如下，仅供真实数据就绪后使用。执行需显式指定 `--execute` 和一个新的输出目录。真实 SFT 还要求 `--init` 指向训练完成的预训练检查点。合成数据会被默认拒绝进入优化阶段。

```sh
python -m iontronic.train --stage pretrain --data capture_pretrain.jsonl \
  --calibration hardware_calibration.json --execute --out runs/pressure_pretrain
python -m iontronic.train --stage sft --data capture_demonstrations.jsonl \
  --calibration hardware_calibration.json --init runs/pressure_pretrain/best.pt \
  --execute --out runs/pressure_sft
```
