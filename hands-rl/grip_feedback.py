"""Additional-budget CEM feedback. Its test cohort is different from the matched runs."""

from pathlib import Path
import multiprocessing as mp
import json
import numpy as np
from high_grip import AitachiCoinV2, action

ROOT = Path(__file__).parent / "grip"
base = np.array(json.loads((ROOT / "strict/prior.json").read_text()))
env = None


def command(e, coeff):
    # Normalized planar position at the start of each sweep.
    pos = (e.core.object_position() - e.core.palm_position())[:2] * 1000
    xy = np.clip((pos - [-10, -5]) / 6, -2, 2)
    x, y, z, w, l, h = coeff[48:].reshape(6, 2) @ xy
    q = coeff[:48].reshape(8, 6).copy()
    q[:, 0] += x
    q[:, 3] += y
    q[:, 2] += z
    q[:, 5] += w
    q[2:6, 1] += l
    q[2:6, 4] += h
    return q


def trial(job):
    global env
    params, seed = job
    if env is None:
        env = AitachiCoinV2(palm_mu=1.2)
    e = env
    e.reset(seed=seed)
    peak = drift = air = reverse = 0
    for i in range(150):
        if i % 8 == 0 and e.brake_at is None:
            q = command(e, params)
        old = e.spin_acc
        _, _, done, tr, info = e.step(action(e, q))
        reverse += max(0, e.spin_acc - old)
        peak = max(peak, info["max_penetration_mm"])
        drift = max(drift, info["drift_mm"])
        air += int(not info["supported"])
        if done or tr:
            break
    ok = bool(info["is_success"])
    val = -info["spin_deg"] - 2 * drift - 20 * reverse - 25 * peak - 3 * air
    val += ok * (65 + (150 - e.step_count) * 2) - 300 * (done and not ok)
    return dict(
        seed=seed,
        score=float(val),
        success=ok,
        deg=float(-info["spin_deg"]),
        drop=bool(info["drop"]),
        steps=e.step_count,
        still=e.still,
        peak=peak,
        drift=drift,
        air=air,
        contacts=e.touches,
    )


if __name__ == "__main__":
    rng = np.random.default_rng(2704)
    mean = np.r_[base.flatten(), np.zeros(12)]
    width = np.r_[
        np.tile([0.013, 0.007, 0.008, 0.013, 0.007, 0.008], 8),
        np.repeat([0.014, 0.014, 0.003, 0.003, 0.003, 0.003], 2),
    ]
    std = width.copy()
    with mp.Pool(13) as pool:
        for gen in range(40):
            n = 40
            candidates = mean + rng.normal(size=(n, 60)) * std
            candidates[0] = mean
            seeds = list(range(8000 + 8 * gen, 8000 + 8 * gen + 6))
            rows = pool.map(
                trial, [(p, s) for p in candidates for s in seeds], chunksize=3
            )
            scores = np.array([r["score"] for r in rows]).reshape(n, -1)
            elite = np.argsort(-(scores.mean(1) * 0.8 + scores.min(1) * 0.2))[:7]
            mean = 0.32 * mean + 0.68 * candidates[elite].mean(axis=0)
            std = np.maximum(
                0.12 * width, 0.36 * std + 0.64 * candidates[elite].std(axis=0)
            )
            print(
                json.dumps(
                    dict(
                        gen=gen,
                        mean=mean.tolist(),
                        best=candidates[elite[0]].tolist(),
                        avg=float(scores[elite[0]].mean()),
                    )
                ),
                flush=True,
            )
        test = pool.map(trial, [(mean, k) for k in range(40000, 40200)])
        (ROOT / "feedback.eval").write_text(json.dumps(test, indent=1))
        (ROOT / "feedback.json").write_text(json.dumps(mean.tolist()))
