"""Frame-wise CEM refinement for the original 3-second deadline; extra budget."""

from high_grip import wave, action, AitachiCoinV2
from pathlib import Path
import multiprocessing as mp
import json
import numpy as np

folder = Path(__file__).parent / "grip"
baseline = wave(json.loads((folder / "prior.json").read_text()))
env = None


def test(arg):
    global env
    cycle, seed, steps = arg
    if env is None:
        env = AitachiCoinV2(palm_mu=1.2)
    env.reset(seed=seed)
    peak = drift = reverse = flight = 0.0
    for i in range(steps):
        old = env.spin_acc
        _, _, done, tr, info = env.step(action(env, cycle))
        reverse += max(env.spin_acc - old, 0.0)
        drift = max(drift, info["drift_mm"])
        peak = max(peak, info["max_penetration_mm"])
        flight += int(not info["supported"])
        if done or tr:
            break
    hit = bool(info["is_success"])
    score = (
        -info["spin_deg"]
        - 18 * reverse
        - 2 * drift
        - 25 * peak
        - 3 * flight
        - 300 * (done and not hit)
        + hit * (200 - i)
    )
    return float(score), float(-info["spin_deg"]), hit


if __name__ == "__main__":
    rng = np.random.default_rng(150)
    width = np.tile([0.06, 0.033, 0.035, 0.06, 0.033, 0.035], (8, 1))
    mean = baseline.copy()
    std = width.copy()
    with mp.Pool(6) as pool:
        for gen in range(55):
            n = 56
            candidates = mean + rng.normal(size=(n, 8, 6)) * std
            candidates[0] = mean
            horizon = 64 if gen < 32 else 100
            samples = 1 if gen < 32 else 2
            data = pool.map(
                test,
                [
                    (cand, 3000 + gen * 8 + i % 4 + 4 * j, horizon)
                    for i, cand in enumerate(candidates)
                    for j in range(samples)
                ],
            )
            results = np.array(data).reshape(n, samples, 3).mean(axis=1)
            elite = np.argsort(-results[:, 0])[:9]
            mean = 0.18 * mean + 0.82 * candidates[elite].mean(axis=0)
            std = np.maximum(
                0.12 * width, 0.35 * std + 0.65 * candidates[elite].std(axis=0)
            )
            print(
                json.dumps(
                    dict(
                        gen=gen,
                        deg=results[elite[0], 1],
                        mean=mean.tolist(),
                        best=candidates[elite[0]].tolist(),
                    )
                ),
                flush=True,
            )
