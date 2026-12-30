# A154 | Simulation, prospective core and exploratory transfer

Twenty human-in-the-loop development fits, one invocation each with a prior review required. Development across four train plants (0–3), three algorithms and independent random streams. Select by minimum family mean paired terminal score gain over pooled ridge, then overall mean. No use of previous evaluations to select on new final streams. A negative winner is allowed. Freeze before testing.

A2 primary: on contact plants 6–8, train fresh motors at 24 independent random seeds, average plants and PPO/A2C/TRPO equally within seed. Compare adaptive fit against pooled ridge and original Adam. Primary endpoint terminal exp(−energy/0.06) at 32 actions. Two-sided paired t intervals, sign flips and Holm across the two primary contrasts. Secondary metrics: return curves, endpoint success (<0.04), lower 5% score, training time. Families, plants and other ablations exploratory. These are known task families.

A1 and A3 exploratory: compare information substitution from observed transition errors with paid readouts under matched observation access. Report delay/noise and incremental cost with lower-tail effects. No safety guarantee off calibration data.

Parallel coverage track independent of selection: pinned Reinforcement-Learning-Policy a4c9d3c, robot control tasks, dense reward, one seed, standard interaction budgets, one update per vector step for SAC/TD3/SAC-TR instead of 16. Include sensitivity and alignment branches. This track measures breadth, not statistical superiority. Additional standard Gymnasium and ORCA tasks are separate tests. No hardware claims.
