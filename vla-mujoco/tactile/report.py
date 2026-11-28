"""Verify the branch ledger and generate the public evaluation report."""
import hashlib
import json
from pathlib import Path
import csv
import numpy as np
from .collect import COMMANDS
from .train import scores, OUT
def read(name):
    return list(csv.DictReader((OUT/name).open()))
def main():
    meta=json.loads((OUT/"manifest.json").read_text())
    for path,h in meta["hashes"].items():
        assert hashlib.sha256(Path(path).read_bytes()).hexdigest()==h,path
    raw=read("physics.csv"); ev=read("evaluation.csv"); logs=read("training.csv")
    assert len(raw)==222 and len(ev)==1632 and len(logs)==960
    obs=np.load(OUT/"observations.npz")
    assert obs["rgb"].shape==(74,48,64,3) and obs["contact_N"].shape==(74,3,10)
    assert np.isfinite(obs["contact_N"]).all()
    paths={(r["seed"],r["action"]):r for r in raw}
    assert len(paths)==222
    for r in ev:
        branch=paths[r["seed"],r["action"]]
        ok,reward=scores(branch,COMMANDS.index(r["instruction"]))
        assert int(r["success"])==ok and float(r["reward"])==reward and branch["split"]=="test"
    txt="""# ORCA v2 触觉条件握持实验 / Tactile grip benchmark

**问题。** 在撤架前观察同一个圆柱，根据“轻握并限制指尖压力”或“牢固夹持以抵抗扰动”选择屈曲幅度。实验隔离一次握力决策的作用；扰动发生后动作保持固定。已有独立的时序滑移反馈和旋钮实验见 [接触试验](../orca_project/README.md)。

## 数据、动作和监督

在官方 v2 右手几何上放置 45 g 圆柱和移动托架。每个初态记录 64×48 RGB、17 个手部位置分量以及 3 帧五指末节法向力和切向力模长（N，帧间 40 ms）。信号来自 MuJoCo 物体与各末节的碰撞约束，不能当作 ORCA Hall 阵列的实测波形。RGB 经 4×4 网格池化。两种指令用固定二值编码，与融合表征相乘后输出三档屈曲目标。该轻量 VLA 从头训练，语言能力限于这两条指令。

三档为 0.55、0.95、1.35 rad。每个初态保存完整积分状态，从同一点独立运行三种动作。控制保持 3.2 s，每 20 ms 采样一次，仿真步长 2 ms。0.1 s 开始撤架，0.8–0.92 s 沿轴施加 0、1、3 或 6 N。训练和评测分别随机化预夹持幅度、毫米级摆位、摩擦和扰动力。策略观察早于扰动，无法预知抽取的脉冲幅值。对照共享相同物理分支。

- 切分为 40 个训练、10 个验证、24 个测试初态；同一初态的两条指令和三条物理分支归入同一集合。归一化仅使用训练集。
- BC 模仿训练集三条候选分支中回报最高者。PPO 每次只消费所采动作的回报，训练单步上下文策略。每个方法 3 个种子、80 轮、每轮 96 次抽样；BC 每轮更新一次，PPO 更新四次，裁剪宽度 0.2，基线拟合回报。固定最后一轮权重执行贪心评测。
- blind 从训练到测试屏蔽触觉；mask 系列只在测试时屏蔽对应通道，并以训练均值替代。oracle 读取所有候选动作结果，代表这组动作对给定回报的上界。

## 评分协议与结果

以预夹持前的物体位置为位移原点。两指接触占比从动作后 0.2 s 起计算，末节法向力 >0.02 N 算接触。漂移 >100 mm 判掉落并提前终止。两条指令均要求运行到时限且最大漂移 <60 mm；轻握另要求单指峰值 ≤12 N，牢固握持另要求至少 90% 采样点存在两个末节接触。阈值是本仿真夹具的设计指标。原撤架试验采用另一组起点和阈值，成功率须分别解读。

回报为成功指示量减去掉落惩罚 0.6、每毫米漂移惩罚 0.003（上限 100 mm）；轻握每超出 12 N 一牛顿扣 0.02，稳握按缺失的双指接触比例扣最多 0.2。

| 策略 / 测试条件 | 轻握通过 | 稳握通过 | 掉落 | 平均峰值 N | 平均漂移 mm |
|---|---:|---:|---:|---:|---:|
"""
    for method,abl in dict.fromkeys((r["method"],r["ablation"]) for r in ev):
        rows=[r for r in ev if (r["method"],r["ablation"])==(method,abl)]
        def rate(ins):
            v=[int(r["success"]) for r in rows if r["instruction"]==ins]
            return f"{sum(v)}/{len(v)}"
        txt+=f'| {method} / {abl} | {rate(COMMANDS[0])} | {rate(COMMANDS[1])} | {sum(int(r["dropped"]) for r in rows)}/{len(rows)} | {np.mean([float(r["peak_tip_N"]) for r in rows]):.2f} | {np.mean([float(r["max_drift_mm"]) for r in rows]):.1f} |\n'
    txt+="\n### 触觉的配对效应\n\n按物理初态聚合两条指令与三个训练种子。以下为加触觉减去去触觉的通过率差，以及按 24 个初态配对重采样 10,000 次的百分位 95% 区间。训练种子间不确定性未单独估计。\n"
    for method in ("bc","ppo"):
        def group(key):
            vals=[r for r in ev if r["method"]==key and r["ablation"]=="intact"]
            return np.array([np.mean([int(r["success"]) for r in vals if int(r["seed"])==s]) for s in meta["splits"]["test"]])
        delta=group(method+"-touch")-group(method+"-blind")
        ci=np.percentile(np.random.default_rng(981).choice(delta,(10000,24)).mean(1),[2.5,97.5])*100
        txt+=f'\n- {method.upper()}：{delta.mean()*100:+.1f} 个百分点，区间 [{ci[0]:+.1f}, {ci[1]:+.1f}]。\n'
    txt+="""
同一批摆位、动作和传感时刻限制了结论。接触力可能和预夹持关节位置高度相关。比较表中 blind、测试时 mask 和固定动作可检验收益；动作后的在线纠偏、未见物体及真机跨域效果仍待测量。

## 复现与原始记录

从仓库的 vla-mujoco 目录运行。模型源提交为 78580a550c30cf03e3d984380227eeeca4d06b26。

```bash
git clone https://github.com/orcahand/orcahand_description /tmp/orca-description
git -C /tmp/orca-description checkout 78580a550c30cf03e3d984380227eeeca4d06b26
export MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1
python -m tactile.collect /tmp/orca-description/v2/scene_right.xml
python -m tactile.train
python -m tactile.report
```

[原始传感快照](../results/tactile/observations.npz) · [222 条动作分支](../results/tactile/physics.csv) · [960 条逐轮优化记录](../results/tactile/training.csv) · [逐次抽样索引与动作](../results/tactile/training-batches.npz) · [逐回合含负例评分](../results/tactile/evaluation.csv) · [权重与 SHA-256](../results/tactile/manifest.json)。抽样数组按训练代码的种子、BC/PPO、blind/touch、轮数排序，每条存储观测指令组合索引和动作。训练日志包含目标函数、价值误差、熵、精确 KL、裁剪比例和独立验证回报。

## 公开研究与硬件对接

- ORCA 官方区分 Touch 与基础款。真机首先确认五指通道、各指坐标系、零点、单位和采样率，保存同步的原始帧；标准款的关节或电机反馈应另设基线。[硬件](https://www.orcahand.com/models/touch) · [驱动](https://github.com/orcahand/orca_core/blob/main/orca_core/hardware_hand_sensing.py)
- VLA-Touch 将触觉用于规划及动作修正。本实验限定决策点并加入语言、视觉与触觉遮蔽，以检验各模态作用。[论文](https://arxiv.org/abs/2507.17294)
- VTDexManip 研究视觉触觉预训练与灵巧操作强化学习。这里采用等数据预算、相同初态及固定动作基线，便于分离接触输入的贡献。[作者代码与基准](https://github.com/LQTS/VTDexManip)
- Touch100k 提供触觉图像与语言配对数据，传感模态与五指力信号不同。本实验训练数据完全来自上述 MuJoCo 采集。[论文](https://arxiv.org/abs/2406.03813)

真机验收建议在测试前冻结物料、力限和位移阈值，按物体、材质和采集日期留出；每个条件保留全部成功、掉落、超时与接管，报告首次成功率、掉落率、峰值力、恢复时间和端到端 P95。恢复时间只统计确有滑移且恢复的回合，同时列出未恢复数。当前没有这套触觉策略的真机试次。
"""
    Path("tactile/README.md").write_text(txt)
if __name__=="__main__": main()
