"""Generate the four-language README (experiment report) from summary.json.

Languages: English | 中文 | 日本語 | 한국어
Run after scripts/aggregate.py whenever results change.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

LABEL = {"ppo": "PPO", "trpo": "TRPO", "ppo_kl": "PPO-KL", "td3": "TD3", "sac": "SAC", "ppo_rb": "TR-PPO-RB",
         "ppo_espo": "ESPO", "ppo_ppg": "PPG", "ppo_exo": "ExO-PPO",
         "ppo_pbrs": "PBRS+PPO", "ppo_rnd": "RND+PPO"}
ORDER = list(LABEL)


def fmt(v, d=3, dash="--"):
    if v is None:
        return dash
    try:
        return dash if v != v else f"{v:.{d}f}"
    except TypeError:
        return dash


def results_table(summary, task, L):
    rows = []
    best = None
    for algo in ORDER:
        e = next((e for e in summary if e["task"] == task and e["algo"] == algo), None)
        if not e:
            continue
        score = (e["success_rate"], -(e.get("finish_time") or 9e9))
        if best is None or score > best[0]:
            best = (score, LABEL[algo])
    for algo in ORDER:
        e = next((e for e in summary if e["task"] == task and e["algo"] == algo), None)
        if not e:
            continue
        name = LABEL[algo] + (" ⭐" if best and best[1] == LABEL[algo] else "")
        rows.append(
            f'| {name} | {e["seeds"]} | {fmt(e["success_rate"])}±{fmt(e.get("success_rate_std"))} '
            f'| {fmt(e.get("finish_time"), 2)} | {fmt(e.get("penetration_mean_mm"), 2)} '
            f'| {fmt(e.get("train_auc"), 2)} | {int(e.get("wall_seconds", 0) / 60)} |')
    head = (f'| {L["m_method"]} | {L["m_seeds"]} | {L["m_success"]} | {L["m_time"]} '
            f'| {L["m_pen"]} | {L["m_auc"]} | {L["m_wall"]} |')
    sep = "|---|---|---|---|---|---|---|"
    return "\n".join([head, sep] + rows), (best[1] if best else "--")


LANGS = {
    "en": {
        "nav": "Language: **English** | [中文](README.zh.md) | [日本語](README.ja.md) | [한국어](README.ko.md)",
        "title": "# Aitachi-Hands — Open 17-DOF Dexterous-Hand Platform & PPO-Improvement Controlled Study",
        "intro": (
            "**Aitachi-Hands** couples the CC-BY-4.0 [ORCA Hand v2](https://github.com/orcahand) "
            "(17 DOF, tendon-driven) with measured Feetech-HLS servo calibration, a safety-gated "
            "serial protocol, MuJoCo/Isaac-Lab simulation, and a controlled reinforcement-learning "
            "comparison — everything from one repository."),
        "quick": "## Quick Start",
        "m_method": "Method", "m_seeds": "Seeds", "m_success": "Success ±σ",
        "m_time": "Time (s)", "m_pen": "Pen. (mm)", "m_auc": "Reward AUC",
        "m_wall": "Wall (min)",
        "t_free": "### Task 1 · Collision-free free posing (5 fingers, no self-fighting)",
        "t_seq": "### Task 2 · Rapid gesture sequence V → OK → OPEN",
        "best": "Best (success, then time)",
        "protocol_head": "## Experimental Protocol",
        "protocol": (
            "- **Matrix**: 2 tasks × 11 methods × 3 seeds = 66 runs, 150 000 environment steps each.\n"
            "- **Shared backbone**: residual action `cmd = prior + 0.3·π(s)` with 0.15 rad/cycle rate limit; "
            "the zero policy is a solvable direct baseline, so all methods optimize the same correct prior.\n"
            "- **Networks**: 256×256 for every method (PPG uses a shared trunk by construction).\n"
            "- **Evaluation**: deterministic policy, 25 fixed seeds (7001–7025) per run; success, arrival/"
            "sequence time and self-penetration are hard metrics.\n"
            "- **Stack**: MuJoCo 3.3.7 · torch 2.11.0+cu130 · Stable-Baselines3 2.9.2 · RTX 3070 Laptop.\n"
            "- **Training curves use episode reward**: sampled-noise rollouts structurally record ~0 "
            "training-time successes (hold-window criterion), a known artifact documented in the report."),
        "deviations_head": "## Disclosed Deviations from Original Papers",
        "deviations": (
            "1. **TR-PPO-RB**: per-state KL is proxied by |log ρ| > 0.5 (SB3 does not store old distribution parameters); "
            "rollback coefficient c = (1+ε)/(1−ε) = 1.5.\n"
            "2. **RND**: single value head (paper uses separate value heads + non-episodic intrinsic returns); "
            "intrinsic weight 0.5 with running normalization.\n"
            "3. **ExO-PPO**: smooth compression implemented as ε·tanh saturation of log-ratio beyond the trust region.\n"
            "4. **OPPO**: cited only (LLM serving-overlap systems paper; no inference loop in this robot study).\n"
            "5. PBRS shaping adds no terminal-potential correction on time-limit truncation (success terminates at Φ≈0).\n"
            "6. **TD3/SAC cadence**: gradient updates every 4 env steps in batches of 4 (update-to-data ratio 1:1, "
            "identical to the papers; the batching is a wall-clock optimization on a single laptop GPU).\n"
            "7. **TD3/SAC device**: mixed by measurement — free TD3 s2/s3 and SAC s1/s3+seq ran on GPU; SAC s2 ran on CPU (WSL thread contention made CPU slower: 3h+ vs 2h04m GPU). Updates are mathematically equivalent; devices are recorded per-run in config.json.\n"
            "8. **RND module device**: forced to CPU after per-child CUDA contexts deadlocked inside SubprocVecEnv workers (two consecutive seq hangs); free-task RND runs completed on the GPU module before the fix — values are numerically equivalent.\n"
            "9. **RND vec-env backend**: after four consecutive seq-task pipe deadlocks, RND runs use DummyVecEnv (8 envs stepped in one process). Rollout semantics (n_steps per env, batch sizes) are bit-identical; only stepping is sequential."),
        "repro_head": "## Reproduce",
        "assets": "> The 111 MB MuJoCo model is not committed — run `python scripts/fetch_assets.py` "
                  "(or set `AHAND_MODEL_ROOT` to an existing orca_v2 copy).",
        "limits_head": "## Limitations",
        "limits": (
            "Simulation-scoped results; deployment requires the separate guarded replay pipeline "
            "(rate-limited segments, current/temperature/voltage/stall protection, camera correction). "
            "One fixed budget — per-method tuning could reorder rankings; this is a *controlled* comparison."),
        "results_head": "## Results",
        "cross_head": "Cross-study context (RLP benchmark)",
        "c_method": "Method", "c_note": "Note",
        "c_src": "Source",
        "links_head": "## Deliverables",
        "links": (
            "- 📕 Textbook (19-page PDF, Chinese): `textbook/main.pdf`\n"
            "- 📄 IEEE paper: `paper/ieee_main.pdf` (results auto-generated from `results/summary.json`)\n"
            "- 📊 12 comparison figures: `figures/`\n"
            "- 🧾 Servo command appendix: textbook Appendix A / `docs/`\n"
            "- 🌐 Project site: http://115.190.62.87/Aitachi-Hand/"),
    },
    "zh": {
        "nav": "语言：[English](README.md) | **中文** | [日本語](README.ja.md) | [한국어](README.ko.md)",
        "title": "# Aitachi-Hands —— 开源 17 轴灵巧手平台与 PPO 改进方法受控对比研究",
        "intro": (
            "**Aitachi-Hands** 是 17 自由度腱绳驱动灵巧手平台，机械本体采用开源 CC BY 4.0 手体设计 [ORCA Hand v2](https://github.com/orcahand)（依许可保留署名），"
            "打通实测飞特 HLS 舵机标定、带安全护栏的串口协议、MuJoCo / Isaac Lab 仿真，"
            "以及一套受控强化学习对比实验——全部出自同一仓库。"),
        "quick": "## 快速开始",
        "m_method": "方法", "m_seeds": "种子数", "m_success": "成功率 ±σ",
        "m_time": "时间 (s)", "m_pen": "穿透 (mm)", "m_auc": "奖励AUC",
        "m_wall": "耗时 (分)",
        "t_free": "### 任务一 · 五指自由活动不打架（自碰撞约束达标）",
        "t_seq": "### 任务二 · V → OK → OPEN 快速手势序列",
        "best": "最优（先成功率后时间）",
        "protocol_head": "## 实验协议（严格口径）",
        "protocol": (
            "- **矩阵**：2 任务 × 11 方法 × 3 种子 = 66 跑，每跑 150 000 环境步。\n"
            "- **共享骨干**：残差动作 `指令 = 目标先验 + 0.3·π(s)`，每周期限速 0.15 rad；"
            "零策略即可解直接基线，所有方法在同一正确先验之上优化。\n"
            "- **网络**：全部 256×256（PPG 按原论文用共享主干）。\n"
            "- **评估**：确定性策略 + 25 个固定种子（7001–7025）；成功率 / 到位或序列时间 / 自穿透为硬指标。\n"
            "- **环境**：MuJoCo 3.3.7 · torch 2.11.0+cu130 · Stable-Baselines3 2.9.2 · RTX 3070 Laptop。\n"
            "- **训练曲线采用回合奖励**：采样噪声使训练期成功率结构性≈0（保持窗判据被噪声打破），"
            "该统计假象在报告中如实披露。"),
        "deviations_head": "## 与原论文的实现偏差（如实披露）",
        "deviations": (
            "1. **TR-PPO-RB**：逐状态 KL 以 |log ρ|>0.5 代理（SB3 不保存旧分布参数）；rollback 系数 c=(1+ε)/(1−ε)=1.5。\n"
            "2. **RND**：单价值头简化（原文双价值头+非回合内在回报）；内在权重 0.5 + 滑动归一化。\n"
            "3. **ExO-PPO**：以 ε·tanh 软饱和实现越界平滑压缩。\n"
            "4. **OPPO**：仅引用不实跑（LLM 服务重叠调度的系统论文，本机器人研究无推理服务环）。\n"
            "5. PBRS 超时截断不加终端势修正（成功终止时 Φ≈0）。\n"
            "6. **TD3/SAC 更新节奏**：每 4 环境步批量更新 4 次（更新/数据比仍为 1:1，与原论文一致；批量化仅为单笔记本 GPU 的墙钟优化）。\n"
            "7. **TD3/SAC 设备**：按实测混合——free TD3 s2/s3 与 SAC s1/s3+seq 用 GPU；SAC s2 用 CPU（WSL 线程争用使 CPU 更慢：3h+ vs GPU 2h04m）。更新数学等价，逐跑设备记录于 config.json。\n"
            "8. **RND 模块设备**：SubprocVecEnv 子进程各自的 CUDA 上下文死锁（seq 连续两次挂死）后强制改 CPU；free 任务 RND 在修复前以 GPU 模块完成——数值等价。\n"
            "9. **RND 向量环境后端**：seq 任务连续四次管道死锁后，RND 跑改用 DummyVecEnv（8 环境单进程串行步进）。rollout 语义（每环境 n_steps、批大小）逐位一致，仅执行串行化。"),
        "repro_head": "## 一键复现",
        "assets": "> 111 MB MuJoCo 模型不入仓——先跑 `python scripts/fetch_assets.py`"
                  "（或将 `AHAND_MODEL_ROOT` 指向已有 orca_v2 目录）。",
        "limits_head": "## 局限",
        "limits": (
            "结果限于仿真；真机部署需另走受护栏的分段回放管线（限速/电流/温度/电压/停滞四重保护+摄像头矫正）。"
            "本对比固定单一预算——逐方法调参可能改变排名，这是一次*受控*对比而非穷举对比。"),
        "results_head": "## 实验结果",
        "cross_head": "跨研究对照（RLP 基准）",
        "c_method": "方法", "c_note": "注记",
        "c_src": "来源",
        "links_head": "## 交付物",
        "links": (
            "- 📕 全栈教材（19 页 PDF，中文）：`textbook/main.pdf`\n"
            "- 📄 IEEE 论文：`paper/ieee_main.pdf`（结果表由 `results/summary.json` 自动生成）\n"
            "- 📊 12 张对比学术图：`figures/`\n"
            "- 🧾 舵机指令附录：教材附录 A / `docs/`\n"
            "- 🌐 项目站点：http://115.190.62.87/Aitachi-Hand/"),
    },
    "ja": {
        "nav": "言語：[English](README.md) | [中文](README.zh.md) | **日本語** | [한국어](README.ko.md)",
        "title": "# Aitachi-Hands — オープンソース17自由度デキスタラスハンドとPPO改良法の制御比較研究",
        "intro": (
            "**Aitachi-Hands** は CC-BY-4.0 の [ORCA Hand v2](https://github.com/orcahand)"
            "（17自由度・腱駆動）を本体とし、実測された Feetech HLS サーボ校正、"
            "安全保護付きシリアルプロトコル、MuJoCo / Isaac Lab シミュレーション、"
            "そして制御された強化学習比較を一つのリポジトリで提供します。"),
        "quick": "## クイックスタート",
        "m_method": "手法", "m_seeds": "シード", "m_success": "成功率 ±σ",
        "m_time": "時間 (s)", "m_pen": "貫通 (mm)", "m_auc": "報酬AUC",
        "m_wall": "学習時間 (分)",
        "t_free": "### タスク1 · 自由姿勢（5指・自己衝突なし）",
        "t_seq": "### タスク2 · V → OK → OPEN 高速ジェスチャー連鎖",
        "best": "最良（成功率→時間）",
        "protocol_head": "## 実験プロトコル",
        "protocol": (
            "- **行列**: 2タスク × 11手法 × 3シード = 66実行、各150,000環境ステップ。\n"
            "- **共通バックボーン**: 残差アクション `cmd = prior + 0.3·π(s)`（0.15 rad/サイクル速度制限）。\n"
            "- **ネットワーク**: 全手法 256×256（PPG は共有トランク）。\n"
            "- **評価**: 決定論的ポリシー、25固定シード（7001–7025）。\n"
            "- **スタック**: MuJoCo 3.3.7 · torch 2.11.0+cu130 · SB3 2.9.2 · RTX 3070 Laptop。"),
        "deviations_head": "## 原論文からの相違（開示）",
        "deviations": (
            "1. **TR-PPO-RB**: 状態ごとのKLを |log ρ|>0.5 で代理。c=1.5。\n"
            "2. **RND**: 単一価値ヘッド簡略版、重み0.5。\n"
            "3. **ExO-PPO**: ε·tanh 軟飽和による平滑圧縮。\n"
            "4. **OPPO**: 引用のみ（LLMサービス論文のため実行せず）。\n"
            "5. PBRS はタイムアウト終端でポテンシャル補正なし。\n"
            "6. **TD3/SAC**: 4ステップごとに4更新（UTD 1:1 は原論文同様）。"),
        "repro_head": "## 再現手順",
        "assets": "> 111 MB の MuJoCo モデルはリポジトリ外 — `python scripts/fetch_assets.py` を実行"
                  "（または `AHAND_MODEL_ROOT` を既存の orca_v2 に設定）。",
        "limits_head": "## 限界",
        "limits": (
            "結果はシミュレーション範囲。実機展開には保護付き再生パイプラインが別途必要。"
            "単一予算の制御比較であり、手法別チューニングで順位は変わり得る。"),
        "results_head": "## 結果",
        "cross_head": "他研究との对照（RLP ベンチマーク）",
        "c_method": "手法", "c_note": "備考",
        "c_src": "出典",
        "links_head": "## 成果物",
        "links": (
            "- 📕 教科書（19ページPDF・中国語）: `textbook/main.pdf`\n"
            "- 📄 IEEE論文: `paper/ieee_main.pdf`\n"
            "- 📊 12枚の比較図: `figures/`\n"
            "- 🧾 サーボ指令付録: 教科書付録A\n"
            "- 🌐 プロジェクトサイト: http://115.190.62.87/Aitachi-Hand/"),
    },
    "ko": {
        "nav": "언어: [English](README.md) | [中文](README.zh.md) | [日本語](README.ja.md) | **한국어**",
        "title": "# Aitachi-Hands — 오픈소스 17-자유도 로봇 손 플랫폼과 PPO 개선법 통제 비교 연구",
        "intro": (
            "**Aitachi-Hands**는 CC-BY-4.0 [ORCA Hand v2](https://github.com/orcahand)"
            "(17자유도, 텐던 구동) 본체에 실측된 Feetech HLS 서보 캘리브레이션, "
            "안전 보호 직렬 프로토콜, MuJoCo / Isaac Lab 시뮬레이션, "
            "그리고 통제된 강화학습 비교를 하나의 저장소로 제공합니다."),
        "quick": "## 빠른 시작",
        "m_method": "방법", "m_seeds": "시드", "m_success": "성공률 ±σ",
        "m_time": "시간 (s)", "m_pen": "관통 (mm)", "m_auc": "보상AUC",
        "m_wall": "학습시간 (분)",
        "t_free": "### 과제 1 · 자유 자세(5지, 자가충돌 없음)",
        "t_seq": "### 과제 2 · V → OK → OPEN 빠른 제스처 연쇄",
        "best": "최우수(성공률→시간)",
        "protocol_head": "## 실험 프로토콜",
        "protocol": (
            "- **행렬**: 2과제 × 11방법 × 3시드 = 66실행, 각 150,000 환경 스텝.\n"
            "- **공통 백본**: 잔차 행동 `cmd = prior + 0.3·π(s)`(주기당 0.15 rad 속도 제한).\n"
            "- **네트워크**: 전 방법 256×256(PPG는 공유 트렁크).\n"
            "- **평가**: 결정론 정책, 25 고정 시드(7001–7025).\n"
            "- **스택**: MuJoCo 3.3.7 · torch 2.11.0+cu130 · SB3 2.9.2 · RTX 3070 Laptop."),
        "deviations_head": "## 원 논문과의 차이(공개)",
        "deviations": (
            "1. **TR-PPO-RB**: 상태별 KL을 |log ρ|>0.5로 대리, c=1.5.\n"
            "2. **RND**: 단일 가치 헤드 간소화, 가중치 0.5.\n"
            "3. **ExO-PPO**: ε·tanh 연화 포화로 평활 압축.\n"
            "4. **OPPO**: 인용만(LLM 서빙 시스템 논문).\n"
            "5. PBRS 타임아웃 종단 전위 보정 없음.\n"
            "6. **TD3/SAC**: 4스텝당 4더 업데이트(UTD 1:1 동일)."),
        "repro_head": "## 재현",
        "assets": "> 111 MB MuJoCo 모델은 저장소에 포함되지 않음 — `python scripts/fetch_assets.py` 실행"
                  "(또는 `AHAND_MODEL_ROOT`를 기존 orca_v2로 설정).",
        "limits_head": "## 한계",
        "limits": (
            "결과는 시뮬레이션 범위. 실기기 배포에는 보호된 재생 파이프라인이 별도로 필요. "
            "단일 예산의 통제 비교이며 방법별 튜닝으로 순위는 변할 수 있음."),
        "results_head": "## 결과",
        "cross_head": "교차 연구 대조(RLP 벤치마크)",
        "c_method": "방법", "c_note": "비고",
        "c_src": "출처",
        "links_head": "## 산출물",
        "links": (
            "- 📕 교재(19쪽 PDF, 중국어): `textbook/main.pdf`\n"
            "- 📄 IEEE 논문: `paper/ieee_main.pdf`\n"
            "- 📊 12장 비교 그림: `figures/`\n"
            "- 🧾 서보 명령 부록: 교재 부록A\n"
            "- 🌐 프로젝트 사이트: http://115.190.62.87/Aitachi-Hand/"),
    },
}

REPRO = {
    "en": """```bash
git clone https://github.com/aitachi/Aitachi-Hand && cd Aitachi-Hands
python scripts/fetch_assets.py          # official orca_v2 model (not committed)
bash scripts/smoke_all.sh               # 13-path smoke (~4 min)
bash scripts/run_matrix_all.sh          # full 66-run matrix (~6-8 h, RTX 3070)
python scripts/aggregate.py             # results/summary.{csv,json}
python scripts/make_figures.py          # figures/fig01..fig12
python scripts/gen_results_snippet.py   # refresh IEEE paper numbers
python scripts/gen_readme.py            # refresh this README
```""",
    "zh": """```bash
git clone https://github.com/aitachi/Aitachi-Hand && cd Aitachi-Hands
python scripts/fetch_assets.py          # 官方 orca_v2 模型（不入仓）
bash scripts/smoke_all.sh               # 13 条路径冒烟（约 4 分钟）
bash scripts/run_matrix_all.sh（约 6-8 小时，RTX 3070）
python scripts/aggregate.py             # results/summary.{csv,json}
python scripts/make_figures.py          # figures/fig01..fig12
python scripts/gen_results_snippet.py   # 刷新 IEEE 论文数字
python scripts/gen_readme.py            # 刷新本 README
```""",
    "ja": """```bash
git clone https://github.com/aitachi/Aitachi-Hand && cd Aitachi-Hands
python scripts/fetch_assets.py          # 公式 orca_v2 モデル
bash scripts/smoke_all.sh               # 13パス スモークテスト(~4分)
bash scripts/run_matrix_all.sh          # 66実行の全行列(~6-8時間)
python scripts/aggregate.py             # results/summary.{csv,json}
python scripts/make_figures.py          # figures/fig01..fig12
```""",
    "ko": """```bash
git clone https://github.com/aitachi/Aitachi-Hand && cd Aitachi-Hands
python scripts/fetch_assets.py          # 공식 orca_v2 모델
bash scripts/smoke_all.sh               # 13경로 스모크(~4분)
bash scripts/run_matrix_all.sh          # 66실행 전체 매트릭스(~6-8시간)
python scripts/aggregate.py             # results/summary.{csv,json}
python scripts/make_figures.py          # figures/fig01..fig12
```""",
}


def render_cross(L):
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from cross_study import RLP_CROSS_STUDY, SOURCE_NOTE
    head = f"| {L['c_method']} | E1 | E2 | E3 | {L['c_note']} |"
    rows = [head, "|---|---|---|---|---|"]
    for m, e1, e2, e3, note in RLP_CROSS_STUDY:
        rows.append(f"| {m} | {e1} | {e2} | {e3} | {note} |")
    return "\n".join([
        f"## {L['cross_head']}",
        "",
        "\n".join(rows),
        "",
        f"*{L['c_src']}: {SOURCE_NOTE.split('：', 1)[-1]}*",
        "",
    ])


def _g(L, key, en):
    """Localized string with English fallback (ja/ko reuse EN for table headers)."""
    return L.get(key, en)


def render_diag_table(summary, L):
    """Optimizer diagnostics for the PPO family (training tail)."""
    h_method = _g(L, "m_method", "Method")
    head = (f"| {h_method} | clip frac | approx KL | max ratio | ESPO stop% | PPG aux KL |")
    rows = [head, "|---|---|---|---|---|---|"]
    ppo_family = ["ppo", "trpo", "ppo_kl", "ppo_rb", "ppo_espo", "ppo_ppg",
                  "ppo_exo", "ppo_pbrs", "ppo_rnd"]
    for algo in ppo_family:
        e = next((e for e in summary if e["algo"] == algo and e["task"] == "seq"), None)
        if not e:
            continue
        def f(k, d=4):
            v = e.get(k)
            return "--" if v is None or v != v else f"{v:.{d}f}"
        stop = f("espo_stop_frac", 2)
        aux = f("ppg_aux_kl", 4)
        rows.append(f"| {LABEL[algo]} | {f('clip_frac')} | {f('approx_kl')} | {f('ratio_max', 2)} | {stop} | {aux} |")
    return "\n".join(rows)


def render_eff_table(summary, L):
    """Sample efficiency + wall clock, both tasks."""
    h_method = _g(L, "m_method", "Method")
    head = (f"| {h_method} | free: steps→90% | free AUC | free wall | seq: steps→90% | seq AUC | seq wall |")
    rows = [head, "|---|---|---|---|---|---|---|"]
    for algo in ORDER:
        cells = [LABEL[algo]]
        for task in ("free", "seq"):
            e = next((e for e in summary if e["algo"] == algo and e["task"] == task), None)
            if not e:
                cells += ["--", "--", "--"]
                continue
            s90 = e.get("steps_to_90")
            s90 = f"{int(s90/1000)}k" if s90 else "--"
            auc = e.get("train_auc")
            auc = f"{auc:.2f}" if auc is not None and auc == auc else "--"
            wall = f"{int((e.get('wall_seconds') or 0)/60)}m"
            cells += [s90, auc, wall]
        rows.append("| " + " | ".join(cells) + " |")
    return "\n".join(rows)


def render_phase_table(summary, L):
    """Task-2 per-phase decomposition (successful episodes)."""
    h_method = _g(L, "m_method", "Method")
    head = f"| {h_method} | V (s) | OK (s) | OPEN (s) | total (s) |"
    rows = [head, "|---|---|---|---|---|"]
    for algo in ORDER:
        e = next((e for e in summary if e["algo"] == algo and e["task"] == "seq"), None)
        if not e or e.get("phase_v") is None:
            continue
        v, ok, op = e["phase_v"], e["phase_ok"], e["phase_open"]
        rows.append(f"| {LABEL[algo]} | {v:.2f} | {ok:.2f} | {op:.2f} | {v+ok+op:.2f} |")
    return "\n".join(rows)


FIGURES = [
    ("fig01_learning_free.png", "Task 1 learning curves (smoothed episode reward, 3 seeds)"),
    ("fig02_learning_seq.png", "Task 2 learning curves"),
    ("fig03_final_success.png", "Final success rate (deterministic 25-seed eval, mean±σ)"),
    ("fig04_finish_time.png", "Arrival / sequence time"),
    ("fig05_sample_efficiency.png", "Sample efficiency: steps to 90% of final training reward"),
    ("fig06_ppo_diagnostics.png", "PPO-family optimizer diagnostics (clip/KL/ratio/AUC)"),
    ("fig07_espo_stopping.png", "ESPO early stopping: KL trace + stop-epoch histogram"),
    ("fig08_reward_group.png", "Reward-shaping group (PBRS/RND vs PPO) + RND intrinsic tail"),
    ("fig09_eval_box.png", "Evaluation time distributions (box plots)"),
    ("fig10_phase_decomposition.png", "Task-2 per-phase time decomposition (V/OK/OPEN)"),
    ("fig11_wallclock.png", "Wall-clock efficiency: final success vs training time"),
    ("fig12_safety_penetration.png", "Safety proxy: max self-penetration during evaluation"),
    ("fig13_cross_study.png", "Cross-study comparison (RLP benchmark, static data)"),
]

FIG_CAPTIONS_ZH = {
    "fig01_learning_free.png": "任务一学习曲线（平滑回合奖励，3 种子）",
    "fig02_learning_seq.png": "任务二学习曲线",
    "fig03_final_success.png": "最终成功率（确定性 25 种子评估，均值±σ）",
    "fig04_finish_time.png": "到位/序列时间对比",
    "fig05_sample_efficiency.png": "样本效率：达到最终训练奖励 90% 所需步数",
    "fig06_ppo_diagnostics.png": "PPO 族优化器诊断（clip 率/KL/最大比率/AUC）",
    "fig07_espo_stopping.png": "ESPO 早停：KL 轨迹与停止轮分布",
    "fig08_reward_group.png": "奖励塑形组（PBRS/RND 对比 PPO）与 RND 内在量尾部",
    "fig09_eval_box.png": "评估集时间分布（箱线图）",
    "fig10_phase_decomposition.png": "任务二相位时间分解（V/OK/OPEN）",
    "fig11_wallclock.png": "墙钟效率：最终成功率 vs 训练时长",
    "fig12_safety_penetration.png": "安全代理指标：评估期最大自穿透",
    "fig13_cross_study.png": "跨研究对比（RLP 基准，静态数据）",
}


def render_figures(lang):
    parts = []
    for fname, en_cap in FIGURES:
        cap = FIG_CAPTIONS_ZH.get(fname, en_cap) if lang == "zh" else en_cap
        parts.append(f"![{cap}](figures/{fname})")
        parts.append(f"*{cap}*")
        parts.append("")
    return "\n".join(parts)


ATTR_TABLE = (
    "| Evidence | Result | Verdict |\n"
    "|---|---|---|\n"
    "| TRPO drift (default init, 10k-500k, 2 seeds free + seq) | 0.000 at every checkpoint | budget & slow-drift hypotheses refuted |\n"
    "| TRPO 500k final (3.3x budget) | 0.000 free & seq | not a budget limitation |\n"
    "| TRPO matched-init (log_std=-1.5) free | 0.80 @10k -> 0.36 -> 0.04 | exploration-scale mismatch destroys the prior; CG updates then erode it |\n"
    "| TRPO matched-init seq | 0.000 at all checkpoints | structural failure under 3-phase hold criteria |\n"
    "| RND lambda 0.5 vs 0.05 (both tasks) | 0.000 across the board | direction conflict (intrinsic novelty vs hold-window), not scale |\n"
    "| RND CONTROL lambda=0 (both tasks) | **1.000 / 1.000** (0.30s / 1.14s) | wrapper & backend harmless; dose-response isolates the intrinsic signal |\n"
    "| TRPO matched-init, 3 seeds (free) | 10k: {0.80, 1.00, 0.84} -> 150k: {0.04, 0.40, 0.52} | triple-seed replication of rescue-then-erode |\n"
    "| seq SAC entropy ablation (-16 -> -4) | 0.000 | structural: not an entropy-scale effect; off-policy bootstrapping vs 3-phase criteria |\n"
)

ATTR_TABLE_ZH = (
    "| 证据 | 结果 | 判定 |\n"
    "|---|---|---|\n"
    "| TRPO 漂移曲线（默认 init，10k-500k，free×2 种子+seq） | 每个检查点均 0.000 | 预算假说与缓慢漂移假说双双否证 |\n"
    "| TRPO 500k 终评（3.3 倍预算） | free/seq 均 0.000 | 非预算限制 |\n"
    "| TRPO 匹配 init（log_std=-1.5）free | 0.80@10k → 0.36 → 0.04 | 探索尺度失配摧毁先验；CG 更新继而侵蚀 |\n"
    "| TRPO 匹配 init seq | 全检查点 0.000 | 三相位保持判据下结构性失败 |\n"
    "| RND λ=0.5 vs 0.05（双任务） | 全 0.000 | 方向冲突（新颖性 vs 保持窗），非尺度问题 |\n"
    "| RND 对照组 λ=0（双任务） | **1.000 / 1.000**（0.30s / 1.14s） | wrapper 与后端无害；剂量-反应锁定内在信号为唯一病因 |\n"
    "| TRPO 匹配 init 三种子（free） | 10k：{0.80, 1.00, 0.84} → 150k：{0.04, 0.40, 0.52} | 救回-再侵蚀机制三种子复现 |\n"
    "| seq SAC 熵消融（−16→−4） | 0.000 | 结构性失败：非熵尺度效应；离策略自举 vs 三相位判据 |\n"
)

ATTR_VERDICT_EN = (
    "**Verdict**: TRPO's failure is a two-stage mismatch - (1) default exploration scale "
    "(log_std_init=0, 4.7x the PPO family's) destroys the solvable residual prior within "
    "10k steps and never recovers; (2) even with matched init on Task 1, conservative "
    "CG+line-search updates erode a rescued 0.80 down to 0.04 - the zero-policy prior is "
    "near-optimal and TRPO's improvement steps actively hurt it. On Task 2 TRPO fails "
    "structurally regardless of init. RND's negative result is a direction conflict: the "
    "single-value-head simplification lets novelty reward fight the hold-window criteria "
    "at any weight. Full curves: fig14; data: hands-rl/results_attribution/.")

ATTR_VERDICT_ZH = (
    "**判定**：TRPO 失败是两阶段失配——（1）默认探索尺度（log_std_init=0，为 PPO 族的 4.7 倍）"
    "在 1 万步内摧毁可解残差先验且永不恢复；（2）任务一即便匹配 init 救回 0.80，保守的 CG+线搜"
    "更新仍将其侵蚀至 0.04——零策略先验本已近优，TRPO 的每一步“改进”都在损害它；任务二则无论 "
    "init 均结构性失败。RND 负结果为方向冲突：单价值头简化下，新颖性内在奖励在任何权重下都与"
    "保持窗判据对抗。完整曲线见 fig14；数据在 hands-rl/results_attribution/。")


def render_attr(lang):
    zh = lang == "zh"
    head = ("### Negative-Result Attribution (7-run follow-up)" if not zh
            else "### 负结果归因（7 跑追试）")
    table = ATTR_TABLE_ZH if zh else ATTR_TABLE
    verdict = ATTR_VERDICT_ZH if zh else ATTR_VERDICT_EN
    return "\n".join([head, "", table, "", verdict, "",
                      "![attribution](figures/fig14_attribution.png)", ""])


OBJ_LABEL = {"ppo": "PPO", "trpo": "TRPO", "sac": "SAC", "td3": "TD3",
             "ppo_rb": "TR-PPO-RB", "ppo_espo": "ESPO", "ppo_ppg": "PPG",
             "ppo_exo": "ExO-PPO", "ppo_kl": "PPO-KL", "ppo_pbrs": "PBRS+PPO",
             "ppo_rnd": "RND+PPO"}
OBJ_ORDER = ["trpo", "sac", "td3", "ppo", "ppo_pbrs", "ppo_rnd",
             "ppo_kl", "ppo_espo", "ppo_exo", "ppo_rb", "ppo_ppg"]
OBJ_TASKS = {
    "stick": ("Chopstick twirl (180°)", "筷子捻转（180°）", "stick_trpo_s3"),
    "cap": ("Bottle-cap flip (180°)", "瓶盖翻面（180°）", "cap_sac_s3"),
    "coin": ("Coin palm-spin (360°)", "硬币掌心转（360°）", "coin_sac_s2"),
}


def obj_table(obj_summary, task, zh):
    rows = ["| Method | Budget | Success | Net rotation (deg) | Drop |",
            "|---|---|---|---|---|"]
    for algo in OBJ_ORDER:
        for budget, key in (("200k", f"{task}:{algo}"), ("600k", f"{task}:{algo}_ext")):
            e = obj_summary.get(key)
            if not e:
                continue
            rows.append(
                f'| {OBJ_LABEL[algo]} | {budget} '
                f'| {fmt(e["success_mean"], 2)}±{fmt(e["success_std"], 2)} (best {fmt(e["success_best"], 2)}) '
                f'| {fmt(e["spin_deg_mean"], 1)}±{fmt(e["spin_deg_std"], 1)} (best {fmt(e["spin_deg_best"], 1)}) '
                f'| {fmt(e["drop_rate_mean"], 2)} |')
    best_key = f"{task}:trpo"
    return "\n".join(rows)


def render_objects(lang):
    zh = lang == "zh"
    root = Path(__file__).resolve().parents[1]
    obj_path = root / "results" / "objects_summary.json"
    if not obj_path.is_file():
        return ""
    obj = json.loads(obj_path.read_text(encoding="utf-8"))
    n_runs = sum(e.get("n", 0) for e in obj.values())
    out = []
    out.append(f"### Object-Twirl Dexterous Tasks — in-hand coin / chopstick / bottle-cap "
               f"({n_runs} runs, RTX 3090 ×2)" if not zh else
               f"### 物体操控任务——掌上转硬币 / 捻筷子 / 翻瓶盖（{n_runs} 跑，RTX 3090 ×2）")
    out.append("")
    out.append("Three freejoint object tasks on the palm-up ORCA v2 hand (scene rotated so "
               "gravity is tangential to the grasp): net-rotation reward counted only inside "
               "the hold region, drop = failure. Same 16-DoF residual servo stack, 11 "
               "algorithms, 3 seeds; a 3×-budget (600k) extension probes budget-vs-task "
               "difficulty. GIFs are best deterministic episodes (2× slow-mo)." if not zh else
               "掌心朝上场景（整机旋转使重力变为持握切向）下的三个自由关节物体任务：净旋转奖励仅在持握区内累计，掉落即失败。同一 16 自由度残差伺服栈，11 算法 × 3 种子；另做 3 倍预算（600k）延长实验区分预算与任务难度。GIF 为最佳确定性回合（2× 慢动作）。")
    out.append("")
    for task in ("stick", "cap", "coin"):
        title, title_zh, gif = OBJ_TASKS[task]
        out.append(f"#### {title_zh if zh else title}")
        out.append("")
        out.append(f"![{task}]({'gifs/' + gif + '.gif'})")
        out.append("")
        out.append(obj_table(obj, task, zh))
        out.append("")
    out.append("**Findings** — chopstick: TRPO champion (0.57, best seed 0.88); bottle-cap: "
               "SAC champion (0.16, best 0.28, 117.7°), and 3× budget lifts TRPO 0.07→0.20 / "
               "TD3 0.03→0.11; coin (360°): unsolved — every algorithm flat at 600k, i.e. the "
               "bottleneck is task/reward design, not compute. PPO family (7 variants) stuck "
               "on the prior in all three tasks; off-policy / trust-region methods sweep the "
               "podium. Engineering: palm-up `orient` wrapper, grid-searched stable placement "
               "(zero-action holds, <26° passive drift), shake-resistant net-rotation reward, "
               "GPU-heavy presets (512² nets, 4096–8192 batches, SAC 1:8 UTD) sustaining "
               "88–100% GPU on two idle RTX 3090s, offline CUDA torch install (no pip) on "
               "air-gapped hosts, EGL offscreen render + ffmpeg pipe for videos." if not zh else
               "**结论**——筷子：TRPO 夺冠（0.57，最佳种子 0.88）；瓶盖：SAC 夺冠（0.16，最佳 0.28 / 117.7°），3 倍预算使 TRPO 0.07→0.20、TD3 0.03→0.11；硬币（360°）：未解——600k 下全线持平，瓶颈在任务/奖励设计而非算力。PPO 七变体在三任务上全部卡死先验；off-policy/信任域包揽前三。工程要点：掌心朝上 orient 旋转体、网格搜索稳定放置（零动作静置、被动漂移 <26°）、防甩落刷分的净旋转奖励、GPU 重载预设（512² 网络、4096–8192 batch、SAC 1:8 更新比）双 3090 持续 88–100% 利用率、离线无 pip 装 CUDA torch、EGL 离屏渲染 + ffmpeg 管道出片。")
    out.append("")
    return "\n".join(out)


def render(lang: str, summary, n_runs: int) -> str:
    L = LANGS[lang]
    zh = lang == "zh"
    out = [L["title"], "", L["intro"], "", L["nav"], ""]
    paper_b = {
        'en': '**[Paper B · When a better value fit fails to improve the policy](hands-rl/paper_b/paper.pdf)** · [19-page study and data](hands-rl/paper_b/README.md) · [New tests](hands-rl/paper_b/UPDATE.md) · [Chinese report](hands-rl/paper_b/report.html) · [A + C](hands-rl/paper_a/decision/synthesis/AC.md). An early update advantage faded after 15 further updates. A separate 72-seed neural replication found no reliable gain from constraining optimizer-aware weights.',
        'zh': '**[论文 B · 价值预测更准，为什么策略没有更好？](hands-rl/paper_b/paper.pdf)** · [19 页论文与数据](hands-rl/paper_b/README.md) · [补验结论](hands-rl/paper_b/UPDATE.md) · [中文报告](hands-rl/paper_b/report.html) · [A+C 合稿说明](hands-rl/paper_a/decision/synthesis/AC.md)。一次选出的更新在继续训练 15 次后未保持平均优势。72 个新种子的独立复验未证实优化器感知权重收缩带来稳定提升。',
    }
    if lang in paper_b:
        out += [paper_b[lang], ""]
    paper_a = {
        'en': '**[A171 · When Does Reinforcement Learning Overpay for Information?](hands-rl/paper_a/decision/synthesis/paper.pdf)** · [33 studies](hands-rl/paper_a/decision/synthesis/README.md) · On frozen Ant controllers, local calibration improved both online metrics over source transfer in three of four conditions. The gains did not cover calibration over 200 starts. Recomputing the worst decile reversed six of twelve online comparisons.\n\n**[A167 · SAC with a signal prior](hands-rl/paper_a/decision/prior_sac/README.md)** · [Paper B](hands-rl/paper_a/decision/paperB.pdf) · The prior increased the benefit of the actor penalty, yet the combined policy lost to the signal rule in all 20 pairs.\n\n**[A166 · SAC factorial test](hands-rl/paper_a/decision/factorial/README.md)** · [Paper B](hands-rl/paper_a/decision/paperB.pdf) · The actor penalty gained 0.10948. Reward correction added 0.00864. No clear synergy.\n\n**[A165 · Learning sensing effort under hidden drift](hands-rl/paper_a/decision/paperA.pdf)** · [20 reviews and tests](hands-rl/paper_a/decision/joint/README.md) · PPO, SAC and TD3 improved against matched neural baselines but trailed a nominal model rule.\n\n**[A161–A164 · Delayed sensing and matched-budget tests](hands-rl/paper_a/decision/supplement/README.md)** · [Searchable report](hands-rl/paper_a/decision/report.html) · Delivery forecasts improve mean return in one model. Candidate replacement shows no clear gain across eleven tasks.\n\n**[Paper B · Decision-aware critic selection](hands-rl/paper_a/decision/paperB.pdf)** · [A · Sensing](hands-rl/paper_a/decision/paperA.pdf) · [C · Baseline audit](hands-rl/paper_a/decision/paperC.pdf) · [20 rounds](hands-rl/paper_a/decision/README.md) · [Report](hands-rl/paper_a/decision/report.html). Two of six contrasts favored the proposal. The gain over MSE on new tasks came entirely from queue control. Task-tuned fixed critics won on the development set.\n\n**[Paper A · DVA-RL](hands-rl/paper_a/dva/paper.pdf)** · [Report](hands-rl/paper_a/dva/report.html) · [Evidence ledger](hands-rl/paper_a/dva/history.md) · [16 ablations and 51 new motor fits](hands-rl/paper_a/dva/README.md). Timing preference reversed while sensing still lost value. Matched comparisons did not establish synergy or a reliable critic gain.\n\n**[Paper A · Decision weighting and transfer rejection](hands-rl/paper_a/regret/paper.pdf)** · [Report](hands-rl/paper_a/regret/report.html) · [27 deep runs](hands-rl/paper_a/regret/README.md). Small positive drive effects missed the primary threshold and passed a separate follow-up. Static late sensing matched protected Fetch transfer.\n\n**[Paper A · Does predicting expiry improve control?](hands-rl/paper_a/expiry/paper.pdf)** · [Offline report](hands-rl/paper_a/expiry/report.html) · [Five-task results](hands-rl/paper_a/expiry/README.md). More accurate validity estimates did not establish a net gain. Joint sensing tied greedy at zero delay by design and missed the primary superiority criterion.\n\n**[Paper A · When does waiting pay?](hands-rl/paper_a/timing/paper.pdf)** · [Report](hands-rl/paper_a/timing/report.html) · [Data](hands-rl/paper_a/timing/README.md). A bias shock reversed preferred sensing time. Joint scheduling saved 83.31% of reads versus early sensing and trailed tuned greedy by 0.0128 net points.\n\n**[Paper A · Does a critic need to adapt?](hands-rl/paper_a/evidence/paper.pdf)** · [Offline archive](hands-rl/paper_a/evidence/report.html) · [Paired results](hands-rl/paper_a/evidence/README.md). The selected estimator improved on the historical fixed fit but did not beat a matched fixed penalty. Walker PPO success averaged 87.27% adaptive and 88.91% fixed over 20 seeds.\n\n**[Paper A · Which part of an adaptive critic helps?](hands-rl/paper_a/substitute/paper.pdf)** · [Offline research archive](hands-rl/paper_a/substitute/report.html) · [Evidence](hands-rl/paper_a/substitute/README.md). Across 24 paired seeds, the enriched approach gained 0.219 terminal score points over ridge. Adaptive interpolation did not outperform the fixed enhanced predictor.\n\n**[Paper A · Learning when to pay for sensing](hands-rl/paper_a/paired/paper.pdf)** · [Paired experiments](hands-rl/paper_a/paired/README.md). Feedback candidates qualified in 21/40 cells, up from 13. Screened policies saved 17.81% of additional readings. Exact gradient integration had no clear advantage. TRPO and hexagonal rotation remain unresolved.\n\n**[Paper A · When is one measurement enough?](hands-rl/paper_a/frontier/paper.pdf)** · [20 reviews and paired data](hands-rl/paper_a/frontier/README.md). At eight actions of delay, the screened one-order rule saved 7.85% for SAC and 9.44% for TD3 against one early order. Overall 13/40 groups qualified. Hexagonal caps still failed the full rotation test.\n\n**[Paper A · When sensors arrive late](hands-rl/paper_a/triage/paper.pdf)** · [Joint risk bounds, 20 reviews and replication](hands-rl/paper_a/triage/README.md). The raw policy recovered positive net gain at long delays, but success still fell at 12 steps. The joint screen enabled 3 of 40 groups. An independent SAC follow-up saved 6.75–7.02% of readings at 8 steps by limiting purchases to one. Hexagonal caps remain unsolved.\n\n**[Paper A · When does a robot benefit from measuring again?](hands-rl/paper_a/recheck/paper.pdf)** · [20 reviews and replication data](hands-rl/paper_a/recheck/README.md). With immediate readings and possible actuator shifts, success rose from 94.130% to 95.110% with 5.634% fewer readings. PPO and A2C improved. Long delays reversed the gain. Hexagonal caps still failed.\n\n**[Paper A · When is a robot safe to skip a measurement?](hands-rl/paper_a/bound/paper.pdf)** · [Reviewed fits and replication data](hands-rl/paper_a/bound/README.md). Twenty fits and 24 validation seeds. The rule skipped 19.55% of readings and improved pooled success by 0.139 percentage points. PPO and A2C failed the success criterion. Includes a coupled arm and ORCA.\n\n**[Paper A · Contact and delayed sensing](hands-rl/paper_a/contact_value/paper.pdf)** · [20 reviewed rounds, code and data](hands-rl/paper_a/contact_value/README.md). Across 24 training seeds and five motor families, the rule skipped 29.71% of readings. Net utility rose 0.061 points while success fell 0.117 percentage points. Contact-specific gains remain uncertain.\n\n**[Paper A · Why a useful sensing rule can buy too little](hands-rl/paper_a/sequential/paper.pdf)** · [20 reviewed rounds and data](hands-rl/paper_a/sequential/README.md). Across three held-out servo models, selective purchases gained 0.081 points over equal-volume random allocation but lost 0.042 to buying every usable packet. Includes 24 fresh seeds and a MuJoCo contact check.\n\n**[Paper A · Is a second measurement worth buying?](hands-rl/paper_a/dynamic/paper.pdf)** · [Data and 40 interventions](hands-rl/paper_a/dynamic/README.md). Across five algorithms and five tasks, source-only allocation trailed buying twice by 0.057 net points. Task calibration saved fees and gained 0.635 points, with slightly lower success. The independent PPO interval included zero.\n\n**[Paper A · When should a controller pay for a measurement?](hands-rl/paper_a/paper.pdf)** · [Data, code and replication](hands-rl/paper_a/README.md). With equal request counts, the router gained 1.41 and 1.70 percentage points over random allocation in two PPO panels. It trailed always measuring by 0.60 and 0.67 points. The gains came from Hopper and Walker.',
        'zh': '**[A171 · 强化学习何时会为环境信息支付过高成本？](hands-rl/paper_a/decision/synthesis/paper.pdf)** · [33 轮研究](hands-rl/paper_a/decision/synthesis/README.md) · [中文报告](hands-rl/paper_a/decision/synthesis/report.html) · Ant 四组中三组的本地校准在线均值和尾部均高于来源规则，使用 200 次仍未收回校准费。重排最差一成轨迹后，12 个在线尾部比较中有 6 个由正转负。\n\n**[A167 · SAC 信号先验复验](hands-rl/paper_a/decision/prior_sac/README.md)** · [论文 B](hands-rl/paper_a/decision/paperB.pdf) · 先验增强了策略惩罚的效果，联合方案在 20 组配对中仍全部落后于信号规则。\n\n**[A166 · SAC 四组消融](hands-rl/paper_a/decision/factorial/README.md)** · [论文 B](hands-rl/paper_a/decision/paperB.pdf) · 策略惩罚提高 0.10948，追加奖励修正提高 0.00864，未证实超加性协同。\n\n**[A165 · 未知动力学下的主动测量](hands-rl/paper_a/decision/paperA.pdf)** · [20 轮复审与复算](hands-rl/paper_a/decision/joint/README.md) · PPO、SAC、TD3 的平均与尾部回报均优于各自神经网络基线，仍低于标称解析规则。\n\n**[A161–A164 · 延迟测量和等预算补验](hands-rl/paper_a/decision/supplement/README.md)** · [可检索报告](hands-rl/paper_a/decision/report.html) · 到达时刻预测在单一模型中提高平均收益。11 个任务的等预算对照未证实替换候选有稳定收益。\n\n**[论文 B · 面向动作决策的价值学习](hands-rl/paper_a/decision/paperB.pdf)** · [A · 主动感知](hands-rl/paper_a/decision/paperA.pdf) · [C · 公平性审计](hands-rl/paper_a/decision/paperC.pdf) · [20 轮复审](hands-rl/paper_a/decision/README.md) · [离线汇报](hands-rl/paper_a/decision/report.html)。六项预设比较两项正向。新增任务对 MSE 的收益来自排队控制，开发任务输给分任务调好的固定模型。\n\n**[论文 A · DVA-RL](hands-rl/paper_a/dva/paper.pdf)** · [离线汇报](hands-rl/paper_a/dva/report.html) · [历史成果分级](hands-rl/paper_a/dva/history.md) · [16 组消融和 51 次新训练](hands-rl/paper_a/dva/README.md)。测量时机偏好反转时，购买仍可能亏损。配平后未证实协同收益，Hopper 追加复验未确认优势。\n\n**[论文 A · 动作后悔值和迁移拒绝](hands-rl/paper_a/regret/paper.pdf)** · [离线报告](hands-rl/paper_a/regret/report.html) · [27 次深度训练和历史发现评估](hands-rl/paper_a/regret/README.md)。驱动仿真首批未通过优越性检验，独立复验达到微小正收益。Fetch 回退与固定晚测持平。\n\n**[论文 A · 读数有效期预测更准，控制就更好吗？](hands-rl/paper_a/expiry/paper.pdf)** · [离线汇报](hands-rl/paper_a/expiry/report.html) · [20 轮复审与五任务结果](hands-rl/paper_a/expiry/README.md)。有效性预测改善，主检验未超过同预算贪心。Walker 短程迁移有正增益，Fetch 出现负迁移，ORCA 六角盖仍未成功。\n\n**[论文 A · 何时值得等一等？](hands-rl/paper_a/timing/paper.pdf)** · [离线汇报](hands-rl/paper_a/timing/report.html) · [20 轮复审与数据](hands-rl/paper_a/timing/README.md)。附加偏置突变使早晚测量的优先顺序反转。联合策略比固定早测节省 83.31% 的读数，净分仍比同预算贪心低 0.0128 分。\n\n**[论文 A · 自适应是否超过固定增强？](hands-rl/paper_a/evidence/paper.pdf)** · [中文离线汇报](hands-rl/paper_a/evidence/report.html) · [逐种子复验](hands-rl/paper_a/evidence/README.md)。动态正则未胜过同配置固定拟合。Walker PPO 20 对种子平均成功率分别为 87.27% 和 88.91%。\n\n**[论文 A · 价值基线改进来自哪里？](hands-rl/paper_a/substitute/paper.pdf)** · [单文件中文研究汇报](hands-rl/paper_a/substitute/report.html) · [实验复现](hands-rl/paper_a/substitute/README.md)。24 对种子相对岭回归平均提高 0.219 分，自适应插值未胜过固定增强拟合。\n\n**[论文 A · 反馈、调度与强化学习的贡献](hands-rl/paper_a/paired/paper.pdf)** · [20 轮复审、配对实验与底层算法消融](hands-rl/paper_a/paired/README.md)。更换候选后通过 21/40 组，原为 13 组。筛选后少买 17.81% 的额外读数。精确梯度未显示明确优势，TRPO 和六角盖仍未解决。\n\n**[论文 A · 什么时候只测一次就够了？](hands-rl/paper_a/frontier/paper.pdf)** · [20 轮复审与配对数据](hands-rl/paper_a/frontier/README.md)。延迟 8 步，联合筛选方案相对固定早测在 SAC、TD3 上分别节省 7.85%、9.44% 的读数。总体 13/40 组通过。六角盖超力由 36/72 降至 1/72，仍未完成整圈旋转。\n\n**[论文 A · 传感器晚到时，如何同时保护成功率、成本与尾部风险？](hands-rl/paper_a/triage/paper.pdf)** · [20 轮复审与复现数据](hands-rl/paper_a/triage/README.md)。候选在长延迟下净分转正，但 12 步成功率仍下降。联合筛选仅 3/40 组通过。8 步 SAC 独立补测中，允许延后首测、禁止重复购买可节省 6.75%–7.02% 读数。六角盖仍未成功。\n\n**[论文 A · 动力学突变后，机器人何时值得再测一次？](hands-rl/paper_a/recheck/paper.pdf)** · [20 轮复审、风险上界与复现数据](hands-rl/paper_a/recheck/README.md)。即时送达且执行器偏差可能变化时，成功率从 94.130% 升至 95.110%，付费读数减少 5.634%。PPO、A2C 均改善，长延迟下收益反转。六角瓶盖仍未成功。\n\n**[论文 A · 机器人何时可以少测一次？](hands-rl/paper_a/bound/paper.pdf)** · [20 轮复审与跨任务数据](hands-rl/paper_a/bound/README.md)。少买 19.55% 的测量，整体成功率提高 0.139 个百分点，但 PPO 和 A2C 未通过成功率约束。附双关节机械臂和 ORCA 三指转盖验证。\n\n**[论文 A · 接触与动力学突变下的测量价值](hands-rl/paper_a/contact_value/paper.pdf)** · [20 轮复审与完整数据](hands-rl/paper_a/contact_value/README.md)。五类控制器、24 个新种子。少买 29.71% 的读数，净分提高 0.061，成功率下降 0.117 个百分点。接触组的净收益仍不确定。\n\n**[论文 A · 为什么能挑对读数，却买得太少？](hands-rl/paper_a/sequential/paper.pdf)** · [20 轮复审、数据和中文分析](hands-rl/paper_a/sequential/README.md)。3 种留出动力学、24 个新种子，学习策略比等量随机分配高 0.081 分，比只拒绝过期读数低 0.042 分。附 MuJoCo 碰撞挡块复核。\n\n**[论文 A · 第二次测量值得买吗？](hands-rl/paper_a/dynamic/paper.pdf)** · [中文分析、数据及两轮各 20 次优化](hands-rl/paper_a/dynamic/README.md)。五算法、五任务、每组十个种子。跨任务分配比每次测量低 0.057 个净得分点。加入任务标定后节省费用，净分提高 0.635 点，成功率略降。独立 PPO 复验区间跨零。\n\n**[论文 A · 控制器何时值得为测量付费？](hands-rl/paper_a/paper.pdf)** · [中文报告、数据与复算](hands-rl/paper_a/README.md)。两批完整预算 PPO 的自适应分配比等量随机测量高 1.41 和 1.70 个百分点，比每次测量低 0.60 和 0.67 个百分点。收益集中在 Hopper 和 Walker。',
    }
    if lang in paper_a:
        out += [paper_a[lang], ""]
    out += tripod_section(lang) + coin_section(lang)
    coin_update = {'en': '**Coin V2 · 360° and settle** — A CEM-tuned two-finger controller passed 100/100 held-out trials in 2.44 s median on a low-friction palm (μ=0.20). Double jitter 89/100, μ=1.20 0/100. Simulation only. Historical RL tables below describe V1.', 'zh': '**硬币 V2 · 转满一圈并停稳**\u3000交叉熵法优化的双指控制器在低摩擦掌面（μ=0.20）通过 100/100 个独立测试，中位 2.44 秒。初态扰动加倍为 89/100，μ=1.20 时为 0/100。仅限仿真，下方历史强化学习表格对应 V1。', 'ja': '**コイン V2**\u3000低摩擦の手のひら（μ=0.20）で 360° 回転後に静止。CEM で最適化した制御器は 100/100 回成功、中央値 2.44 秒。初期変動が 2 倍で 89/100、μ=1.20 で 0/100。シミュレーションのみ。従来の学習結果は V1。', 'ko': '**동전 V2**\u3000저마찰 손바닥(μ=0.20)에서 한 바퀴 회전 후 정지. CEM 제어기는 100/100회 성공, 중앙값 2.44초. 초기 변동 2배에서 89/100, μ=1.20에서 0/100. 시뮬레이션 결과이며 기존 학습 표는 V1 기준입니다.'}
    out += [coin_update[lang], '', '[800 trials](hands-rl/coin_v2/README.md) · [Metrics](hands-rl/coin_v2/metrics.json)\n\n![Coin V2](gifs/coin_v2.gif)', '']
    out += [L["results_head"] + f" ({n_runs} runs)", ""]
    for task in ("free", "seq"):
        table, best = results_table(summary, task, L)
        out += [L[f"t_{task}"], table, f'*{L["best"]}: **{best}***', ""]
    # T3 diagnostics
    out += [_g(L, "diag_head", "### Optimizer Diagnostics (PPO family, Task 2 training tail)" if not zh
               else "### 优化器诊断（PPO 族，任务二训练尾部）"), "", render_diag_table(summary, L), ""]
    # T4 efficiency
    out += [_g(L, "eff_head", "### Sample Efficiency & Wall Clock" if not zh
               else "### 样本效率与墙钟"), "", render_eff_table(summary, L), ""]
    # T5 phase decomposition
    out += [_g(L, "phase_head", "### Task-2 Phase Decomposition (successful episodes)" if not zh
               else "### 任务二相位分解（成功回合）"), "", render_phase_table(summary, L), ""]
    # figures gallery
    out += [_g(L, "figs_head", "### Comparison Figures (13)" if not zh
               else "### 对比图集（13 张）"), "", render_figures(lang)]
    # object-twirl extension study
    out += [render_objects(lang)]
    out += [L["protocol_head"], L["protocol"], ""]
    out += [L["deviations_head"], L["deviations"], ""]
    out += [render_attr(lang)]
    out += [render_cross(L)]
    out += [L["quick"], REPRO[lang], "", L["assets"], ""]
    out += [L["limits_head"], L["limits"], ""]
    out += [L["links_head"], L["links"], ""]
    return "\n".join(out)


def current_previews(body,lang):
    for src, target in (("cap_sac_s3", "roll2_ppo_11_blind"), ("coin_sac_s2", "coin_contact")):
        task = src.split("_")[0]
        note = {
            "zh": "查看最新成功回放。下表保留旧任务数据。",
            "en": "Watch the latest successful rollout. The table covers the historical task.",
            "ja": "最新の成功例を見る。下表は旧実験の結果です。",
            "ko": "최신 성공 영상 보기. 표는 이전 실험 결과입니다.",
        }[lang]
        body=body.replace(f"![{task}](gifs/{src}.gif)",f"[{note}](gifs/{target}.gif)")
    return body.replace("](gifs/cap_tuned.gif)", "](gifs/roll2_ppo_11_blind.gif)").replace("](gifs/finger_lift.gif)", "](gifs/roll2_ppo_11_blind.gif)").replace("![Coin V2](gifs/coin_v2.gif)", "[V2 archive](gifs/coin_v2.gif)")


def localization_repair(lang):
    title, result, grasp, control, brake, limit, link = {
        "zh": (
            "定位误差修复｜从离台回碰到悬空停稳",
            "每轴 ±0.18 mm 定位误差下，PPO 从 **105/144（72.9%）提升到 139/144（96.5%）**。48 个初态各用 3 个训练种子。旧版 39 次失败均有离台后回碰，新版恢复其中 38 次，另有 4 次退步。新版 5 次失败均为末段线速率超限。",
            "**预抓与闭合**　按原装指尖网格和测量位置修正预抓。闭合时下探 0.8 mm，抬升时分 16 步回中。只改变下探量，裸指逆运动学基线从 31/48 提高到 47/48。",
            "**交替换位**　三指相差 120 ms，两指承力时第三指卸载回摆。每 360 ms 调整高度、夹紧量和切向行程，训练时加入定位偏差。",
            "**制动**　同一状态切到同一保持目标。64 ms 渐变让训练机上制动初期峰值角速率的中位数从 2.344 降至 0.551 rad/s。两种方式均通过 47/48，Windows 复测均为 41/48。",
            "左图比较完整版本，右图只改变闭合下探量。滚动摩擦、控制器和验收条件同时变化，不能把全部提升归给 PPO。恢复旧滚动参数后 528 次均未通过。",
            "六页修复报告",
        ),
        "en": (
            "Localization error repair | Preventing contact after lift",
            "With ±0.18 mm error per axis, PPO rose from **105/144 (72.9%) to 139/144 (96.5%)** across 48 states and three training seeds. All 39 old failures touched the stand again. Of those, 38 recovered. Four previous passes regressed. All five new failures exceeded the final linear speed limit.",
            "**Grasp** · Fit the stock meshes to the measured position, descend 0.8 mm during closure and recenter over 16 lift increments. Changing only descent raised the IK baseline from 31/48 to 47/48.",
            "**Regrip** · Stagger the fingers by 120 ms so two carry the load during each return. Adjust height, pinch and travel every 360 ms and train with localization bias.",
            "**Brake** · From identical states to the same hold target, a 64 ms ramp cut median early peak angular speed from 2.344 to 0.551 rad/s on Linux. Both branches passed 47/48 there and 41/48 on Windows.",
            "Left shows the full revision. Right isolates descent. Friction, control and scoring changed together, so the full gain cannot be attributed to PPO. All 528 trials failed at the old rolling parameter.",
            "Six-page repair study (Chinese)",
        ),
        "ja": (
            "位置誤差の修正と再接触の防止",
            "各軸 ±0.18 mm の誤差で PPO は **105/144（72.9%）から 139/144（96.5%）** に改善。48 状態を学習シード 3 種で評価しました。旧版の失敗 39 件は全て再接触し、38 件が改善。新たに 4 件が失敗し、失敗 5 件は全て終端の並進速度が超過しました。",
            "**把持**　純正指先と測定位置に合わせ、閉じながら 0.8 mm 下げ、16 段階で中心に戻します。下降量だけを変えると逆運動学は 31/48 から 47/48 に改善しました。",
            "**持ち替え**　120 ms ずつ位相をずらし 2 本で支持。360 ms ごとに高さ、把持力、移動量を補正し、位置誤差を含めて学習しました。",
            "**制動**　64 ms の遷移で初期ピーク角速度の中央値は 2.344 から 0.551 rad/s に低下。両方式とも Linux で 47/48、Windows で 41/48 でした。",
            "左は全変更、右は下降量のみの比較です。摩擦、制御、判定も変わり、改善を PPO 単独に帰属できません。旧転がり摩擦では 528 件全て失敗しました。",
            "修正報告書（中国語、全 6 ページ）",
        ),
        "ko": (
            "위치 오차 보정과 재접촉 방지",
            "축별 ±0.18 mm 오차에서 PPO가 **105/144(72.9%)에서 139/144(96.5%)** 로 향상됐습니다. 초기 상태 48개와 학습 시드 3개를 사용했습니다. 기존 실패 39건 모두 재접촉했고 이 중 38건이 성공으로 바뀌었습니다. 이전 성공 중 4건이 실패로 바뀌었고 새 버전의 실패 5건 모두 마지막 선속도가 초과됐습니다.",
            "**파지**　기본 손끝과 측정 위치에 맞춰 손가락을 닫으며 0.8 mm 내리고 16단계로 중심에 복귀합니다. 하강량만 바꾸면 역기구학 성공이 31/48에서 47/48로 증가했습니다.",
            "**교대**　120 ms 간격으로 두 손가락이 지지합니다. 360 ms마다 높이, 파지력, 이동량을 조절하고 위치 오차를 포함해 훈련했습니다.",
            "**제동**　64 ms 전환으로 초기 최대 각속도 중앙값이 2.344에서 0.551 rad/s로 감소했습니다. 두 방식 모두 Linux에서 47/48, Windows에서 41/48입니다.",
            "왼쪽은 전체 변경, 오른쪽은 하강량만 비교합니다. 마찰과 제어 및 판정도 바뀌어 개선을 PPO에만 귀속할 수 없습니다. 이전 구름 마찰에서는 528건 모두 실패했습니다.",
            "수정 보고서 (중국어 6쪽)",
        ),
    }[lang]
    path = "hands-rl/bare_turn"
    return "\n\n".join([
        "### " + title, result,
        f"![PPO and IK comparison]({path}/repair_rates.png)",
        "\n".join("- " + item for item in (grasp, control, brake)),
        limit,
        f"![Paired outcomes by seed]({path}/repair_pairs.png)",
        f"[{link}]({path}/localization_repair.pdf) · [Force plot]({path}/repair_force.png) · [Linux]({path}/brake_pairs.json) · [Windows]({path}/brake_windows.json)",
        "---",
    ])


def geometry_study(lang):
    title, main, caution, links = {
        "zh": (
            "原装 ORCA 三指空中转盖｜轮廓跟踪与跨引擎复测",
            "固定手腕，三指直接接触。7 种尺寸 × 5 种外形 × 5 档摩擦 × 2 个初态共 350 个场景。4% 椭圆盖从圆形规划的 **0/70** 提高到动态轮廓反馈的 **46/70**。下图精选低摩擦 1.0 下 4 个成功试次，同组 PPO 种子 11 通过 7/14。",
            "全工况 MuJoCo 反馈 **65.14%**，PPO **64.95%**。PyBullet 动态指尖回放调速后分别为 18.29% 和 16.86%。六角盖仍为零，整体未达 90%。回放未复现全部关节，尚无真机结果。",
            "英文论文初稿 · 19 页",
        ),
        "en": (
            "Fixed-wrist ORCA rotation across cap profiles",
            "Seven sizes, five profiles, five friction pairs and two starts give 350 matched scenes. Dynamic feedback raised 4% oval success from **0/70 to 46/70**. The four selected PPO successes below use sliding friction 1.0. Seed 11 passed 7/14 in this subset.",
            "Across all shapes MuJoCo feedback passed **65.14%** and PPO **64.95%**. Retimed PyBullet fingertip replay reached 18.29% and 16.86%. Hexagons failed throughout. The 90% target remains open. No articulated Bullet or hardware validation.",
            "Research draft · 19 pages",
        ),
        "ja": (
            "手首を固定した ORCA の三指回転と輪郭追従",
            "7サイズ、5形状、摩擦5条件、初期状態2通りの350場面で評価。4%の楕円は **0/70 から46/70** に改善。映像は摩擦係数1.0での成功例4件です。同条件でPPOシード11は7/14でした。",
            "全条件でMuJoCoのフィードバックは **65.14%**、PPOは **64.95%**。速度補正したPyBulletの指先再生では18.29%と16.86%。六角形は全件失敗し、90%目標は未達。実機未検証。",
            "英語論文草稿 · 19 ページ",
        ),
        "ko": (
            "손목을 고정한 ORCA 세 손가락 회전과 윤곽 추적",
            "크기 7종, 형상 5종, 마찰 5조건, 초기 상태 2개로 총 350개 장면을 평가했습니다. 4% 타원의 성공 건수는 **0/70에서 46/70** 으로 늘었습니다. 영상은 마찰 계수 1.0의 성공 사례 4건입니다. PPO 시드 11은 이 조건에서 7/14에 성공했습니다.",
            "전체 MuJoCo 피드백 성공률은 **65.14%**, PPO는 **64.95%** 입니다. 속도를 보정한 PyBullet 손끝 재생에서는 18.29%와 16.86%입니다. 육각형은 모두 실패했고 90% 목표는 미달했습니다. 실기 검증 전입니다.",
            "영문 논문 초안 · 19쪽",
        ),
    }[lang]
    path = "hands-rl/geometry"
    return "\n\n".join([
        "<!-- finger-turn -->\n### " + title, main,
        "![Four successful oval replays at sliding friction 1.0](gifs/profile_oval.gif)", caution,
        f"[{links}]({path}/paper.pdf) · [Study III / 中文实验报告](hands-rl/profile/README.md) · [Manuscript]({path}/manuscript.md) · [Data](hands-rl/profile/summary.json) · [Study II](hands-rl/transfer/README.md) · [Study I]({path}/README.md)",
        f"![Contour tracking ablations]({path}/outline.png)",
    ])


def low_roll_section(lang):
    title, demo, data, method, caveat, link = {
        "zh": (
            "0.002 m 滚动摩擦下的原装 ORCA 三指转盖",
            "滑动摩擦 1.2，手腕和手臂固定。拇指、食指、中指直接接触瓶盖，各换位 20 次。PPO 在新测试组首个初态中转过 363.43°，8.12 秒内悬空停稳，离台后零回碰。",
            "原定位误差组从全方法 0/528 提升至 525/528。另留 100 个初态，每轴初始偏移 ±0.45 mm、测量偏差 ±0.18 mm。固定轨迹 95/100，逆运动学 98/100，PPO 297/300，SAC 和 CEM 各 296/300。三个训练种子共用这 100 个初态。",
            "**PPO 修复方法** 先检查交接丢力，再寻找稳定接触位置。运行前将固定安装位置相对上版平移 (+3.0, −1.7, +0.5) mm，重算指尖轨迹。夹持补偿从 4.5 调至 6.5，增加随相位变化的竖直补偿。每 360 ms 由 PPO 微调高度、夹持和行程，终局按末 200 ms 速度峰值扣分。按同一判据对照固定轨迹、无策略基线、旧策略及去掉速度惩罚的重训。留出组去掉惩罚后为 299/300，旧策略直接迁移为 296/300，未证实惩罚有稳定收益。",
            "**结果边界** 只撤回安装调整，逆运动学从 48/48 降到 0/48。主要改善来自抓取几何。旧版 5 次停稳失败本次均通过。相同导出策略在两平台重算得到 Linux 141/144、Windows 143/144，仍有数值差异。仿真结果未经真机验证。",
            "修复报告与 PPO 方法论",
        ),
        "en": (
            "Stock ORCA fingertips at 0.002 m rolling friction",
            "Sliding friction 1.2, fixed arm and wrist. Each finger regrips 20 times. In the first held-out PPO trial the cap turns 363.43° and settles in 8.12 s without touching the stand again.",
            "The original noisy group improved from 0/528 to 525/528. On 100 fresh states (±0.45 mm position, ±0.18 mm measurement bias per axis), fixed passed 95/100, IK 98/100, PPO 297/300, SAC and CEM 296/300 each. Three training seeds reuse those states.",
            "**PPO method** Trace support loss, shift the fixed mount by (+3.0, −1.7, +0.5) mm before the run and refit the trajectories. Raise pinch compensation from 4.5 to 6.5 and add vertical feedforward. PPO adjusts height, pinch and travel every 360 ms. Penalize peak rates in the final 200 ms. Compare fixed, IK, prior policy and retraining without this penalty. Removing the penalty gave 299/300 on held-out states and transferring the prior actor gave 296/300. A consistent penalty benefit was not established.",
            "**Limits** Undoing the mount change alone took IK from 48/48 to 0/48. Geometry drove most of the gain. All five old stopping failures passed. Portable PPO scored 141/144 on Linux and 143/144 on Windows. Simulation only.",
            "Repair study and PPO method (Chinese)",
        ),
        "ja": (
            "転がり摩擦 0.002 m での ORCA 純正指先による回転",
            "滑り摩擦 1.2、腕と手首は固定。各指が 20 回持ち替え、PPO の新規評価の最初の例では 8.12 秒で 363.43° 回転し、台に戻さず静止しました。",
            "従来の誤差群は 0/528 から 525/528 に改善。新規 100 状態では固定軌道 95/100、逆運動学 98/100、PPO 297/300、SAC と CEM は各 296/300。学習シード 3 種で同じ状態を使用しました。",
            "**PPO の手順** 固定位置を開始前に (+3.0, −1.7, +0.5) mm 移し、把持補償を 4.5 から 6.5 に変更。高さを補償し、360 ms ごとに 3 変数を補正します。最後の 200 ms の速度ピークに罰則を与え、新規群で罰則なしの再学習は 299/300、旧方策は 296/300 で、罰則の安定した効果は未確認です。",
            "**限界** 固定位置だけを戻すと逆運動学は 48/48 から 0/48。旧失敗 5 件は全て成功。移植した PPO は Linux 141/144、Windows 143/144。実機未検証です。",
            "修正と PPO の手法（中国語）",
        ),
        "ko": (
            "구름 마찰 0.002 m에서 ORCA 기본 손끝으로 회전",
            "미끄럼 마찰 1.2, 팔과 손목 고정. 손가락마다 20번씩 위치를 바꿉니다. 첫 신규 PPO 사례에서 8.12초간 363.43° 회전 후 공중에서 멈췄습니다.",
            "기존 오차 그룹은 0/528에서 525/528로 개선됐습니다. 신규 100개 상태에서 고정 궤적 95/100, 역기구학 98/100, PPO 297/300, SAC와 CEM은 각각 296/300입니다. 학습 시드 3개에 같은 상태를 사용했습니다.",
            "**PPO 방법** 실행 전 고정 위치를 (+3.0, −1.7, +0.5) mm 이동하고 파지 보상값을 4.5에서 6.5로 높였습니다. 수직 보상을 추가하고 360 ms마다 세 변수를 조정합니다. 마지막 200 ms의 최대 속도에 페널티를 주고 신규 그룹에서 페널티를 뺀 재학습은 299/300, 기존 정책은 296/300으로 일관된 효과는 확인되지 않았습니다.",
            "**한계** 고정 위치만 되돌리면 역기구학이 48/48에서 0/48로 떨어집니다. 기존 실패 5건은 모두 성공했습니다. 이식한 PPO는 Linux 141/144, Windows 143/144입니다. 실물 검증은 하지 않았습니다.",
            "수정 보고서 및 PPO 방법론 (중국어)",
        ),
    }[lang]
    path = "hands-rl/roll2"
    return "\n\n".join([
        "### " + title, demo,
        "![ORCA PPO 0.002 m](gifs/roll2_ppo_11_blind.gif)",
        data, method, f"![Controlled comparisons]({path}/comparison.png)", caveat,
        f"[{link}]({path}/report.pdf) · [Trials]({path}/README.md) · [PPO]({path}/ppo_11_blind.npz)",
    ])


def tripod_section(lang):
    intro = {
        "zh": "**原装 ORCA 三指空中转盖**　手臂和手腕固定，拇指（青绿）、食指（蓝）、中指（紫）直接捏起瓶盖，无附加指垫。每次两指承力、一指回摆，各换位 20 次。PPO 在 8.12 秒内完成抓取、旋转 363.75° 和悬空停稳，离台后未再接触台面。",
        "en": "**An airborne turn with stock ORCA fingertips** · With the arm and wrist fixed, the thumb (teal), index (blue) and middle finger (purple) lift the cap directly, without pads. Two support it while the third repositions, 20 times per finger. In this 8.12 s PPO trial the cap turns 363.75° and settles without touching the stand again.",
        "ja": "**ORCA の純正指先で空中回転**　腕と手首を固定し、パッドを付けずに親指、人差し指、中指でキャップを持ち上げます。2 本で支えながら各指が 20 回ずつ持ち替えます。PPO の例では 8.12 秒で 363.75° 回転し、台に戻さず静止しました。",
        "ko": "**ORCA 기본 손끝으로 공중 회전**　팔과 손목을 고정하고 추가 패드 없이 엄지, 검지, 중지로 뚜껑을 들어 올립니다. 두 손가락이 지지하는 동안 나머지 하나가 위치를 바꿉니다. 손가락마다 20번씩 반복합니다. PPO 시연에서는 8.12초 동안 363.75° 회전하고 공중에서 멈췄습니다.",
    }
    note = {
        "zh": "MuJoCo 新测 96 个初态，每轴定位误差 ±0.18 mm。固定轨迹 94/96，逆运动学 95/96。三个训练种子复用同一组初态，PPO 283/288，SAC 286/288，CEM 280/288。滑动摩擦 1.2，滚动摩擦参数 0.0045 m。恢复旧值 0.002 m 后，五种方法在原 48 个误差初态上全部失败。",
        "en": "MuJoCo, 96 held-out states with ±0.18 mm localization error per axis. Fixed 94/96, IK 95/96. Three training seeds each on those same states gave PPO 283/288, SAC 286/288 and CEM 280/288. Sliding friction 1.2, rolling parameter 0.0045 m. At the previous 0.002 m all five methods failed on all 48 original noisy states.",
        "ja": "MuJoCo で各軸 ±0.18 mm の位置誤差を加えた新規 96 状態で固定軌道 94/96、逆運動学 95/96。同じ状態で学習シード 3 種を評価し、PPO 283/288、SAC 286/288、CEM 280/288。滑り摩擦 1.2、転がり摩擦パラメータ 0.0045 m。旧値 0.002 m では従来の 48 状態で全手法が全試行に失敗しました。",
        "ko": "MuJoCo에서 축별 ±0.18 mm 측정 오차를 적용한 새 초기 상태 96개에서 고정 궤적 94/96, 역기구학 95/96입니다. 같은 상태에서 학습 시드 3개로 PPO 283/288, SAC 286/288, CEM 280/288입니다. 미끄럼 마찰 1.2, 구름 마찰 매개변수 0.0045 m입니다. 이전 값 0.002 m에서는 기존 48개 상태에서 모든 방법이 전부 실패했습니다.",
    }
    return [geometry_study(lang), "", low_roll_section(lang), "",
            "<details><summary>Archive · 0.0045 m</summary>", "",
            intro[lang], "", note[lang], "",
            "[GIF](gifs/bare_ppo_11_new.gif) · [PDF](hands-rl/bare_turn/report.pdf) · [Trials](hands-rl/bare_turn/README.md) · [Previous pad experiment](hands-rl/air/README.md)", "",
            localization_repair(lang), "", "</details>", "",
            "**Thumb screw**", "", "![Thumb screw](gifs/thumb_screw.gif)", "",
            "[PDF](hands-rl/cap_flip/report.pdf) · [PPO / SAC / CEM](hands-rl/cap_flip/README.md)", ""]


def coin_section(lang):
    contact = {
        "zh":"**四指转币 · μ=1.20**　食指、中指、无名指、小指均须有效推动。每 2 ms 检查掌面承载力，3 秒内转满 360° 并停稳。严格通过率为 PPO 67.0%、SAC 69.3%、CEM 69.3%，仅用共享动作和分指卸力为 70/100。动画为 PPO 的一次成功回放。",
        "en":"**Four-finger roll · μ=1.20** · All four fingers must drive the coin, with palm support checked every 2 ms and a settled 360° turn within 3 s. PPO 67.0%, SAC 69.3%, CEM 69.3%. Shared cycle with phased release alone reached 70/100. The GIF shows a successful PPO simulation.",
        "ja":"**4 指での硬貨回転 · μ=1.20**　4 指すべての駆動と 2 ms ごとの掌の支持を確認し、3 秒以内に 360° 回転して静止。PPO 67.0%、SAC 69.3%、CEM 69.3%。共通動作と段階的な解放のみでは 70/100。動画は PPO の成功例。",
        "ko":"**네 손가락 회전 · μ=1.20**　네 손가락의 구동과 2 ms마다 손바닥 지지를 확인하고 3초 안에 360° 회전 후 정지합니다. PPO 67.0%, SAC 69.3%, CEM 69.3%. 공통 동작과 단계적 이완만 사용한 경우 70/100. GIF는 PPO 성공 예시입니다.",
    }
    return [contact[lang], "", "![Four-finger contact](gifs/coin_contact.gif)", "", "[PDF · pp. 4–5](hands-rl/grip/report.pdf) · [Trials](hands-rl/grip/contact/README.md) · [Frame data](hands-rl/grip/contact/final/demo.json)", "", "[Historical benchmarks / 历史实验](hands-rl/grip/README.md)", ""]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", default="hands-rl/results")
    parser.add_argument("--out", default="README.md")
    parser.add_argument("--coin-only", action="store_true", help="Update only the coin section in existing READMEs")
    args = parser.parse_args()
    if args.coin_only:
        for lang, suffix in (("en",""),("zh",".zh"),("ja",".ja"),("ko",".ko")):
            path = Path(args.out).parent / ("README"+suffix+".md")
            original = path.read_text(encoding="utf-8")
            blocks = original.split("\n\n")
            marker = next(i for i, block in enumerate(blocks) if block.startswith(("![Four-finger CEM]", "![Four-finger contact]")))
            assert "hands-rl/grip/report.pdf" in blocks[marker + 1]
            start = next((i for i,b in enumerate(blocks) if b.startswith("<!-- finger-turn -->")), marker-5 if "![Cap flip]" in original else marker-1)
            blocks[start:marker+3] = tripod_section(lang)[::2] + coin_section(lang)[::2]
            path.write_text(current_previews("\n\n".join(blocks),lang), encoding="utf-8")
        return
    data = json.loads((Path(args.results) / "summary.json").read_text(encoding="utf-8"))
    summary, n_runs = data["summary"], data["runs"]
    root = Path(args.out).parent
    header = ("<!-- AUTO-GENERATED by scripts/gen_readme.py - edit that script, "
              "not this file -->\n\n")
    for lang, fname in (("en", "README.md"), ("zh", "README.zh.md"),
                        ("ja", "README.ja.md"), ("ko", "README.ko.md")):
        (root / fname).write_text(current_previews(header + render(lang, summary, n_runs) + "\n",lang),
                                  encoding="utf-8")
        print(f"wrote {fname} ({n_runs} runs)")


if __name__ == "__main__":
    main()
