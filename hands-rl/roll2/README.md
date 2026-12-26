# 原装 ORCA 三指转盖 · 滚动摩擦参数 0.002 m

[六页报告与 PPO 方法论](report.pdf) · [首页 GIF](../../gifs/roll2_ppo_11_blind.gif) · [逐种子统计](summary.json) · [旧版对照](../bare_turn/README.md)

![独立误差测试和分项对照](comparison.png)

## 结论与使用限制

运行前相对上版固定安装位置平移 (+3.0, −1.7, +0.5) mm，重算十个关节的指尖接触轨迹。全程固定腕臂，禁用额外支撑。保留原网格和多点碰撞求解器。滑动摩擦 1.2、扭转参数 0.0002 m、滚动参数 0.002 m。2.5 g 自由圆柱瓶盖直径 28 mm、高 12 mm，无外力或约束辅助。**原安装位置没有达到目标**。仅撤回平移，其他按新版逆运动学控制，48 个初态都曾不足两指承力，0/48 通过。无法重新定位安装的场景须另行验证。

训练集和留出组分开。开发期探索过夹持、相位、安装位置、数值求解选项，原组 190000 用于排查，另用 121000 起的开发样本筛选组合。未把改变碰撞求解器的探索结果计入下表。主试验共 3,608 次。学习方法各用 11、22、33 三个训练种子复测同一批初态，300 次对应 100 个独立初态。

| 组别与初态起号 | 固定轨迹 | 逆运动学 | PPO | SAC | CEM |
|---|---:|---:|---:|---:|---:|
| sensor 原误差 190000 | 46/48 | 48/48 | 144/144 | 144/144 | 143/144 |
| blind 留出误差 330000 | 95/100 | 98/100 | 297/300 | 296/300 | 296/300 |
| main 标准 170000 | 98/100 | 100/100 | 298/300 | 297/300 | 299/300 |
| wide 大偏移 180000 | 5/32 | 32/32 | 93/96 | 93/96 | 96/96 |
| heavy 增重 190000 | 48/48 | 48/48 | 144/144 | 144/144 | 144/144 |

每轴初始偏移 ±0.45 mm，初始偏航 ±180°。前两组另加每轴 ±0.18 mm 的固定观测误差。wide 仅将位置偏移扩大至 ±1.5 mm，heavy 仅将质量与惯量增加 40%。未把大偏移和测量偏差叠加。固定轨迹回放零偏移下录制的关节命令，使用同一安装位置。逆运动学基线用初始定位和夹持补偿。主表单独统计，与奖励对照、诊断分支及跨平台重放不混算。

## 为什么改善

- **先检查承力再训练。** 上版在旧滚动参数下 0/528。新安装位置令末节接触区域改变。仅改安装并重新计算指尖目标，采用旧夹持且不加竖直补偿时为 [46/48](pose_only.json)。新版 [48/48](base_11_sensor.json)，[仅撤回安装调整](mount.json) 直接降到 0/48。接触位置是当前最强的干预证据。
- **夹持与高度一起调。** 120 ms 错相交接，第三指回摆时通过雅可比转置对另外两指施加相向夹持补偿。基准从 4.5 改到 6.5，该控制量不等于实测指力。单独[恢复旧夹持](gain.json) 有 7 次未转满。竖直轨迹按相位乘 0.15 mm，[去掉这一项](feed.json) 有 7 次末段线速率超限。两项有交互，不能简单相加。
- **检查整段速度。** [原五次失败](legacy.json) 分属四个初态，原模型重放逐条转角吻合。末帧均低于阈值，但末 200 ms 峰值为 3.284 至 6.474 mm/s。只把 64 ms 制动加倍仅救回两次。新版五例均通过。留出组仍有一次丢失双指承力和两次超速，详见 PDF 第 4、5 页。

## PPO 修正方法论

1. **保留物理控制器作为零动作基线。** 控制器完成抓取、下探 0.8 mm、回中抬升和交替换位，策略每 360 ms 决策一次，最多 20 步。观测含进度、高度误差、角度误差、带偏差的位置、倾斜和三指法向力。
2. **限制残差。** 网络给出三个 ±1 内的系数，分别调节 0.04 mm 竖直轨迹差量、6.5 ±0.35 夹持补偿、0.320 与 0.322 参考路径之差。只驱动手指。每周期目标 18.25°，终点参考 365°。
3. **奖励和通过标准分开。** 在原高度、转角、姿态、失败惩罚和严格成功奖励上，额外扣除 min(3, 末段峰值角速率/0.1 + 末段峰值线速率/0.003)，单位 rad/s 和 m/s。PPO 使用两层 32 单元，折扣 0.96，学习率 0.0005，每轮采样 128、批量 32、更新 6 轮。PPO 与 SAC 各 2,560 步。CEM 为 8 代各 16 个候选、留 4 个。
4. **控制变量重训。** 同预算去掉速度扣分后，原误差 143/144，留出 299/300。保留扣分为 144/144、297/300。旧策略直接接入新控制器为 142/144、296/300。奖励没有显示稳定增益，录制首页用的是预先指定的新 PPO 种子 11 和首个留出初态。单凭三个种子不能断言哪种算法优越。
5. **逐步验收。** [判据](../bare.py) 与上版裸指实验相同。每 2 ms 一步，共 4,060 步，首次离台后不回碰，不许其他部位接触盖，至少两指各承力超过 1 mN。0.6 s 后相对高度超过 2 mm，朝上分量大于 0.97。转角 360° 至 370°，最大回退小于 1°，旋转阶段任意 100 ms 有进度。每指至少 19 次真实换位且三指交替，每次卸载至少 20 ms、回摆超过 0.10 rad。每指估算正功超过 0.05 mJ，指力峰值小于 6 N。末 200 ms 全部满足角速率低于 0.1 rad/s、线速率低于 3 mm/s。

## 跨平台排查

同一批导出 PPO 权重，Linux NumPy 闭环 141/144，Windows 143/144。Windows 回放 Linux 种子 11 的预录动作 48/48，闭环 47/48。重放预录动作不能代替闭环测试。旧版基线 Linux 47/48、Windows 41/48。新版无策略基线 Linux 48/48、Windows 46/48。

相同源网格顶点下，碰撞多边形编译结果存在差异。Windows 对照仅替换 Linux 的 mesh_poly 系列数据后，旧版 48/48、新版 47/48。这项诊断不用于主实验。共享同一编译模型、起点和全部关节命令时，Linux 原样复现，Windows 从首次指尖受力的下一步起有数值差异。仅改预抓首关节 1e-14 rad 也会改变末段峰值。不能只归因于 NumPy 版本。详见 [Windows](Windows.json)、[Linux](Linux.json)、[敏感性](windows_sensitivity.json) 和 [多边形对照](mesh_legacy.json)。

## 复现

在 hands-rl 目录的独立副本运行，避免覆盖原始数据。Linux 训练环境为 Python 3.10、NumPy 2.2.6，Windows 复核为 Python 3.13、NumPy 2.5.4。均使用 MuJoCo 3.17.0。另需 Gymnasium、PyTorch、Stable-Baselines3、Pillow、Matplotlib 和 ReportLab。非 Windows 生成中文 PDF 请用 REPORT_FONT 指向中文 TrueType 字体。

```bash
python scripts/fetch_assets.py
python roll_audit.py
python -m unittest test_roll test_bare test_air test_finger_turn test_cap
export CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
for method in fixed base; do python roll_train.py "$method" 11; done
for seed in 11 22 33; do
  for method in ppo sac cem; do python roll_train.py "$method" "$seed"; done
  python roll_reward.py "$seed"
done
for task in mount pose_only feed gain brake legacy export platform; do python roll_diag.py "$task"; done
python roll_portable.py export
MUJOCO_GL=egl python roll_render.py ppo_11_blind
python roll_report.py
```

向 Windows 复核副本复制 Linux 生成的 reference.npz、reference.mjb 和 actor_*.npz。编译模型 171 MiB，仅作为本机生成的中间文件，不入库。本次跨机 SHA256 为 e0692220411f74efc4781d3e2b8e6d032ba3b7812954c826c0521e8b85411111。依次执行 `python roll_diag.py platform`、`python roll_diag.py replica`、`python roll_portable.py`、`python roll_sensitivity.py`、`python roll_mesh.py`。诊断脚本依赖相同的网格资源和 MuJoCo 版本。归档复核无需编译模型。
