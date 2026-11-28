# ORCA Hand 灵巧操作实验

三个实验共用一套图像、指令、状态到动作块的基线，以及 MuJoCo 在线后训练。

| 模块 | 已运行的缩减实验 | 对应真机验收 |
|---|---|---|
| 抓持 | 被动滑块由两执行器接触推动并稳定到达目标 | 同一杯位，按指令分别捏杯沿和包握杯身，撤除支架稳定 3 秒 |
| 滑移恢复 | 稳定阶段注入一次速度扰动，评判回到容差并稳定 | 同一扰动协议下比较掉落、恢复时间、误触发和过度夹持 |
| 旋钮 | 推动被动铰链并在两阶段角度目标保持 | 按刻度指令从两侧逼近目标，用独立角度测量评分 |

`official_model.py` 独立验证官方 ORCA v2 手模型。在线对照使用二执行器接触夹具，手指触觉与真机物体示教尚待采集。输入 RGB 为标记栅格，语言支持两个方向的受控词表。第三个标记由仿真速度生成，迁移时应改为由相邻图像估计。执行相位来自仿真判定。基础策略为随机特征加岭回归行为克隆，后训练在冻结表征上运行。

[实验报告](实验报告.html) · [逐回合评测](results/hand/episodes.csv)

## 重现

从本目录运行。

```sh
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
OPENBLAS_NUM_THREADS=1 .venv/bin/python -m manipulation_lab.run hand
.venv/bin/python -m manipulation_lab.infer hand '向正方向操作'
git clone https://github.com/orcahand/orcahand_description.git /tmp/orca-description
.venv/bin/python orca_project/official_model.py /tmp/orca-description/v2/scene_right.xml
```

完整输出在 results/hand。每次运行包含 180 条脚本示教，独立评测种子、两个指令方向和常规/外推初始偏置，逐回合记录误差、接触和策略推理延迟。PPO 各方法使用 3 个训练种子、每种子 8192 个环境步。RL Token 实验采用冻结 BC 表征的 PCA 重构瓶颈及 PPO 残差，MARS 实验采用同一瓶颈与按阶段选择的专家头。

官方 17 轴右手的撤架抓持、扰动与旋钮接触实验见 [运行说明](orca_project/README.md) 和 [逐回合结果](results/orca_contact.csv)。
