# Object-Twirl RL Comparison Matrix (coin / stick / cap) - FINAL

- Hand: ORCA Hand v2 (official MJCF), 16-DoF residual position-servo control, palm-up
- Tasks: AitachiCoin-v1 (palm spin 2pi) / AitachiStick-v1 (chopstick long-axis twirl pi) / AitachiCap-v1 (bottle-cap flip pi, per user demo video)
- Main matrix: 200k x 11 algos x 3 seeds x 3 tasks = 99 runs; ext rows = 600k budget study (34 runs, 2 in flight)
- Hosts: wen02 + wen03 (RTX 3090), torch 2.14.1+cu126, heavy presets, GPU sustained 88-100%
- Headlines: stick TRPO 0.57 (best .88); cap SAC 0.16 (best .28); coin unsolved at 2pi (budget NOT the bottleneck, all ext flat); PPO-family stuck on all 3 tasks; cap TRPO 0.07->0.20 and TD3 0.03->0.11 with 3x budget
- Videos: videos/ (stick top5 + coin top3 + cap top4 + baselines, 1280x720 2x slow-mo)

| task | algo | n | success | spin(deg) | reward | drop |
|---|---|---|---|---|---|---|
| cap | ppo | 3 | 0.00±0.00 (best 0.00) | 10.3±0.5 (best 10.9) | -164.12±4.63 | 0.00 |
| cap | ppo_espo | 3 | 0.00±0.00 (best 0.00) | 11.4±1.5 (best 13.2) | -179.78±0.65 | 0.00 |
| cap | ppo_exo | 3 | 0.00±0.00 (best 0.00) | 11.4±1.5 (best 13.2) | -179.78±0.65 | 0.00 |
| cap | ppo_kl | 3 | 0.00±0.00 (best 0.00) | 11.4±1.5 (best 13.2) | -179.78±0.65 | 0.00 |
| cap | ppo_pbrs | 3 | 0.00±0.00 (best 0.00) | 10.5±1.0 (best 11.8) | -163.93±4.20 | 0.00 |
| cap | ppo_ppg | 3 | 0.00±0.00 (best 0.00) | 11.7±1.6 (best 13.7) | -181.94±0.59 | 0.00 |
| cap | ppo_rb | 3 | 0.00±0.00 (best 0.00) | 11.4±1.5 (best 13.2) | -179.78±0.65 | 0.00 |
| cap | ppo_rnd | 3 | 0.00±0.00 (best 0.00) | 9.8±0.5 (best 10.4) | -138.52±7.49 | 0.00 |
| cap | sac | 3 | 0.16±0.09 (best 0.28) | 111.3±6.6 (best 117.7) | -101.58±27.97 | 0.15 |
| cap | sac_ext | 1 | 0.12±0.00 (best 0.12) | 96.4±0.0 (best 96.4) | -123.11±0.00 | 0.20 |
| cap | td3 | 3 | 0.03±0.02 (best 0.04) | 40.6±17.9 (best 53.8) | -137.74±103.20 | 0.07 |
| cap | td3_ext | 3 | 0.11±0.12 (best 0.28) | 76.7±26.5 (best 102.2) | -109.14±61.88 | 0.04 |
| cap | trpo | 3 | 0.07±0.07 (best 0.16) | 35.3±19.5 (best 62.7) | -31.88±1.15 | 0.00 |
| cap | trpo_ext | 3 | 0.20±0.14 (best 0.32) | 64.5±39.6 (best 108.0) | -30.12±1.49 | 0.00 |
| coin | ppo | 3 | 0.00±0.00 (best 0.00) | 10.4±1.3 (best 12.2) | -3.34±0.18 | 0.03 |
| coin | ppo_espo | 3 | 0.00±0.00 (best 0.00) | 12.8±4.9 (best 19.5) | -3.40±0.43 | 0.03 |
| coin | ppo_exo | 3 | 0.00±0.00 (best 0.00) | 12.8±4.9 (best 19.5) | -3.40±0.43 | 0.03 |
| coin | ppo_ext | 6 | 0.00±0.00 (best 0.00) | 13.3±2.2 (best 17.4) | -3.36±0.37 | 0.02 |
| coin | ppo_kl | 3 | 0.00±0.00 (best 0.00) | 12.8±4.9 (best 19.5) | -3.40±0.43 | 0.03 |
| coin | ppo_pbrs | 3 | 0.00±0.00 (best 0.00) | 15.5±2.0 (best 17.8) | -3.05±0.11 | 0.03 |
| coin | ppo_pbrs_ext | 6 | 0.01±0.01 (best 0.04) | 14.8±4.3 (best 23.0) | -3.57±0.44 | 0.02 |
| coin | ppo_ppg | 3 | 0.00±0.00 (best 0.00) | 13.3±1.8 (best 15.4) | -3.14±0.09 | 0.04 |
| coin | ppo_rb | 3 | 0.00±0.00 (best 0.00) | 12.8±4.9 (best 19.5) | -3.40±0.43 | 0.03 |
| coin | ppo_rnd | 3 | 0.00±0.00 (best 0.00) | 13.0±1.4 (best 14.4) | -3.00±0.48 | 0.01 |
| coin | ppo_rnd_ext | 3 | 0.00±0.00 (best 0.00) | 18.1±6.1 (best 25.3) | -3.96±1.52 | 0.01 |
| coin | sac | 3 | 0.00±0.00 (best 0.00) | 24.2±8.6 (best 32.2) | -4.91±1.65 | 0.04 |
| coin | sac_ext | 1 | 0.00±0.00 (best 0.00) | 17.1±0.0 (best 17.1) | -3.64±0.00 | 0.00 |
| coin | td3 | 3 | 0.00±0.00 (best 0.00) | 20.3±5.1 (best 27.2) | -4.35±0.83 | 0.01 |
| coin | td3_ext | 6 | 0.00±0.00 (best 0.00) | 20.8±11.9 (best 40.2) | -4.77±1.45 | 0.03 |
| coin | trpo | 3 | 0.01±0.02 (best 0.04) | 20.0±10.1 (best 34.3) | -3.34±0.26 | 0.03 |
| coin | trpo_ext | 6 | 0.03±0.03 (best 0.08) | 27.6±12.0 (best 44.8) | -3.68±0.92 | 0.02 |
| stick | ppo | 3 | 0.12±0.09 (best 0.24) | 75.6±6.7 (best 85.0) | 3.20±0.81 | 0.00 |
| stick | ppo_espo | 3 | 0.00±0.00 (best 0.00) | 32.7±2.6 (best 36.0) | -1.14±0.08 | 0.00 |
| stick | ppo_exo | 3 | 0.00±0.00 (best 0.00) | 32.7±2.6 (best 36.0) | -1.14±0.08 | 0.00 |
| stick | ppo_kl | 3 | 0.00±0.00 (best 0.00) | 32.7±2.6 (best 36.0) | -1.14±0.08 | 0.00 |
| stick | ppo_pbrs | 3 | 0.15±0.04 (best 0.20) | 71.5±10.4 (best 85.9) | 3.59±0.56 | 0.00 |
| stick | ppo_ppg | 3 | 0.00±0.00 (best 0.00) | 30.1±1.4 (best 31.7) | -1.30±0.12 | 0.00 |
| stick | ppo_rb | 3 | 0.00±0.00 (best 0.00) | 32.7±2.6 (best 36.0) | -1.14±0.08 | 0.00 |
| stick | ppo_rnd | 3 | 0.01±0.02 (best 0.04) | 41.9±4.4 (best 48.0) | 1.35±0.25 | 0.00 |
| stick | sac | 3 | 0.44±0.09 (best 0.56) | 134.2±24.6 (best 167.7) | 1.06±2.87 | 0.03 |
| stick | td3 | 3 | 0.33±0.22 (best 0.64) | 106.9±39.8 (best 163.1) | 3.86±1.93 | 0.00 |
| stick | trpo | 3 | 0.57±0.28 (best 0.88) | 138.6±46.5 (best 182.4) | 7.52±3.13 | 0.00 |

[134 runs] -> objects_summary.json
