# ORCA 三指空中旋盖 · 跨算法与外形泛化

[五页报告](ORCA-general.pdf) · [逐场景记录](paired.csv) · [机器可读统计](summary.json)

原装拇指、食指和中指，固定手腕与手臂。严格计分沿用 bare.score，完整时长 8.12 秒。所有结果均为仿真。主实验训练时只用基础控制器，测试时对同一冻结策略开关行程与高度补偿。纯反馈保留轮廓跟踪、分指压力平衡及原反馈，未加入学习残差。

|方法|关闭补偿|开启补偿|每列分母|增益（百分点）|
|---|---:|---:|---:|---:|
|纯反馈|274|306|560|5.71|
|PPO|849|922|1680|4.35|
|SAC|843|924|1680|4.82|
|TD3|872|928|1680|3.33|
|TRPO|838|920|1680|4.88|
|随机阶段 PPO|846|914|1680|4.05|

主表 560 个独立场景按 32 个设置重复，不能按 17,920 个独立样本估计不确定性。旧五类等权对应 summary.main 下各方法的 groups 第三项，扩展八类含三个新倒圆。groups 依次为奇数直径、留出倒圆、原五类、奇数直径且留出倒圆。每项依次记录关闭成功数、开启成功数和分母。shape 顺序见 gx.TEST，friction 顺序见 cg_core.FRICTION。原始 panel 文件按 gx_eval.cases 的任务顺序存储，字段顺序见 gx_stats.KEYS。paired.csv 的场景标识由该顺序还原。

## 修正与边界

- 逐周期估计转角损失、剩余行程和高度漂移，限幅后沿关节轨迹补偿。四种算法三个种子均出现净提升，主要来自滚动摩擦 0.003 m。与开启补偿的纯反馈比较，四种算法的差值区间均跨零。
- 形状与初始朝向已知，直径有标定。几何筛选在一次抓取前枚举六个循环顺序，使用面法线和二维摩擦锥近似。落指提前量按相位给定，尚未实现每次交接在线重规划和实测承力触发。
- 六角盖三批独立初态各 140 个。order 比较五种换指方法，pick 和 sweep 各含九个设置，文件名后两项为径向修正比例与额外内收毫米数。pick 固定其余控制，从支撑函数改为射线边界，零额外内收时 0.6 秒高度超过 2 mm 从 22 增至 140，随后仍会丢失双指支撑。sweep 最佳单次净角 87.95°。三批共 3,220 次均未完成整圈。未启用排序时 margin 和 unsafe_events 为占位值。
- rig 记录 16 个关节的独立激励验证及增益。loaded 每行是场景、源结果、默认、统一增益和逐关节增益。soft 另换位置种子，依次是场景、源结果、逐关节默认接触、3,000 和 12,000 N/m。两批各 100 个源场景，所有 Bullet 指令回放都失败。重放使用源引擎实际产生的指令长度，失败可能截断。未完成接触动力学全参数辨识。不能据此断言独立闭环或真机失败。
- 首轮等预算比较限于每策略 2,048 次决策，未做逐算法超参搜索。优先将每次交接改为负载确认后再放指，用未见初态评估连续 120°、全程双指承力、力峰和完整成功率。保留原 360° 终点标准。

## 复现

在 Aitachi-Hand 的 2a70591 完整工作树中将增量包解压至 hands-rl。先备份同名文件。在该目录按项目依赖配置 Python，使用 NumPy、MuJoCo、Gymnasium、CUDA PyTorch、Stable-Baselines3、sb3-contrib、PyBullet 和 ReportLab。报告脚本依赖 Windows 微软雅黑。训练和批量物理仿真在 Linux 执行，使用 fork 和单线程 BLAS，硬件与引擎版本可能影响边界试次。

只复核已有结果时运行以下命令。

```sh
python gx_stats.py
python -m unittest test_general
python gx_report.py
```

从头运行会改写同名文件，建议另建工作树。运行 gx_train.py 后同步 general 下 15 个 npz 至各评测节点，分别执行三个编号，汇总 panel 文件后复核。npz 仅包含确定性推理参数，不能恢复优化器。

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl
python gx_train.py
python gx_eval.py 0
python gx_eval.py 1
python gx_eval.py 2
python gx_order.py
python gx_pick.py
python gx_sweep.py
python gx_rig.py
python gx_contact.py
python gx_soft.py
python gx_stats.py
python -m unittest test_general
```
