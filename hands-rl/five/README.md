# ORCA 五方案验证

[中文分析 PDF](ORCA-five.pdf) · [逐例配对表](paired.csv) · [配对统计](summary.json)

使用 Aitachi-Hand 的 2a70591 版本作为底座。在 hands-rl 运行。此扩展不替换默认策略。仿真仅验证固定腕臂三指转盖，无实物数据。开发和测试均采用已知尺寸、轮廓及初始朝向。原 MuJoCo 控制器仍估计摩擦，PyBullet 代理按真实摩擦档分组。

## 复现

在 Linux fork 环境中使用底座的 MuJoCo 3.17、PyBullet 3.2.7、NumPy 2.2.6、ORCA 资源和已归档参数。运行完整仿真会写回同名文件。建议在副本中操作。只核对数据可直接执行最后三条。报告生成使用 Windows 的微软雅黑字体，时延测试数据来自本机 Windows。

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python five.py 32000000 0 1 2 3 4 1234
python five.py 33000000 0 4 3 2 1 1234
python five_cross.py
python five_retest.py
python five_joint.py
python five_confirm.py
python five_timing.py
python five_audit.py
python -m unittest test_five
python five_report.py
```

## 对照与数据

- 两组主试验各 350 个初态。0 是原算法，1 至 4 是独立干预，1234 是四项组合。B 是原指尖回放，5 是同一来源搭配分档校准，J 和 J5 分别用方案四轨迹搭配原参数和分档校准。CSV 中 1 表示严格通过，0 表示失败。摩擦编号 0 至 4 依次为 (1.2,2)、(1.2,1.5)、(1.1,2)、(1.0,2)、(1.2,3)，后项单位为毫米。
- 32000000 与 33000000 前缀为源控制试验。development 为校准记录。bullet 与 retest 为原来源回放，joint 文件为方案四来源回放。35000000 前缀为独立拆分与冻结 PPO 种子 11 的重复验证。不同策略复用初态，不视为独立样本。未迁移完整关节闭环，未重新训练 PPO。
- 报告的主要结果按逐例通过标志重建，汇总字段 angle_only 统计完成全时长但角度越界的试次，可能与其他失败条件重叠。Holm 只校正五个主比较。按直径重抽和符号翻转是敏感性分析，未封存新的形状族。

## 工程结论

优先保留 4 作为候选控制臂。下一轮应原样保留圆柱与椭圆测试，新增面法线配对、面与角过渡预接触及不同倒角半径的盲测。仅当六角盖首次换指后的承力、整圈通过率与双引擎一致通过率同时改善，才考虑替换默认策略。
