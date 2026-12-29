"""Evaluate preloading the incoming support pair before allowing release."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "recheck"))
from grip import Pool, bare, json, make, matrix, mj, np, run


def test(k):
    seed, i, j, stroke, gap, lead, boost, lock = k
    stride = 3
    blocks = []
    centering, pinch_gain = (0.0, 6.5)
    e = make(28, "hex").pool[28]
    engine = type(e)
    e.pinch_gain = pinch_gain
    old = engine.advance
    qref = mj.MjData(e.m)
    theta, gain = matrix()
    pressure = np.zeros(3)

    def advance(ctrl, path, pinch=None):
        orig = ctrl.adjust

        def correct(hand, h, q):
            if hand.i >= 3900:
                return orig(hand, h, q)
            origin = orig(hand, h, q)
            if hand.i < 65:
                return origin
            ix = hand.i if hand.i < 300 else 300 + h
            if h % stride == 0:
                qref.qpos[:] = hand.d.qpos
                qref.qpos[:10] = origin
                mj.mj_forward(hand.m, qref)
                dist = bare.measure(hand.m, hand.t, qref)[0]
                phase = (h / 180 + np.arange(3) / 3) % 1
                free = (
                    np.clip((0.11 - abs(phase - 0.835)) / 0.05, 0, 1)
                    if ix >= 300
                    else np.zeros(3)
                )
                target = 0.001 * (-gap + (gap + 1.0) * free)
                if ix >= 300 and lead:
                    force = hand.x[hand.i - 3 : hand.i, 29:32].mean(0)
                    # Release only after the other two contacts carry load.
                    predicted = (phase + lead / 180) % 1
                    release = np.argmin(
                        np.minimum(abs(phase - 0.835), abs(predicted - 0.835))
                    )
                    pair = np.arange(3) != release
                    reserve = force[pair].min()
                    target[pair] -= (
                        boost * 0.001 * np.clip((0.85 - force[pair]) / 0.85, -0.6, 1)
                    )
                    blocked = reserve < 0.22 and free[release] > 0 and bool(lock)
                    blocks.append(int(blocked))
                    if blocked:
                        target[release] = -0.001 * gap
                    if lock >= 4:
                        # Interpolate the release and fall back to geometric pressure.
                        if blocked:
                            target[release] += (
                                0.001
                                * (gap + 1)
                                * free[release]
                                * np.clip(reserve / 0.22, 0, 1)
                            )
                        target += 0.001 * np.clip((force - 3) * 0.09, 0, 0.2)
                        if lock in (5, 6, 7):
                            normal = np.column_stack(
                                (np.cos(theta[ix]), np.sin(theta[ix]))
                            )
                            drift = normal @ (
                                hand.d.qpos[16:18] + 0.008 * hand.d.qvel[-6:-4]
                            )
                            target -= np.clip(
                                (0.35 if lock == 5 else 0.15) * drift, -0.00035, 0.00035
                            ) * (1 - free)
                        if lock == 7:
                            target += 0.001 * np.clip((force - 2.2) * 0.14, 0, 0.32)
                    if 2 <= lock <= 3:
                        target += 0.001 * np.clip((force - 1.6) * 0.24, 0, 0.8)
                        if blocked:
                            target[release] += 0.001 * min(0.9, force[release] * 0.34)
                        if lock == 3:
                            target[pair] -= 0.001 * np.clip(
                                (0.35 - force[pair]) * 0.5, 0, 0.2
                            )
                if centering and hand.i >= 260:
                    ang = theta[ix]
                    normal = np.c_[np.cos(ang), np.sin(ang)]
                    projected = normal @ (
                        hand.d.qpos[16:18] + 0.012 * hand.d.qvel[-6:-4]
                    )
                    target -= np.clip(centering * projected, -0.00045, 0.00045) * (
                        1 - free
                    )
                delta = (target - dist).clip(-0.0012, 0.0012)
                pressure[:] = 0.25 * pressure + 0.75 * delta
            return origin + gain[ix] @ pressure

        ctrl.adjust = correct
        try:
            old(ctrl, path, pinch)
        finally:
            ctrl.adjust = orig

    engine.advance = advance
    try:
        r = run((seed, "hex", i, j, [1, 0.4, 0.2, -2, stroke, 0], "geometry"))
        loads = e.x[300 : r["steps"] - 160, 29:32]
        hit = np.flatnonzero((loads > 0.001).sum(1) < 2)
        r.update(
            gap=gap,
            lead=lead,
            boost=boost,
            lock=lock,
            blocks=sum(blocks),
            sustain=int(hit[0]) if len(hit) else len(loads),
        )
        return r
    finally:
        engine.advance = old


if __name__ == "__main__":
    if sys.argv[1] == "confirm":
        cases = [
            (seed, i, j, 0, 0.35, *p)
            for seed in (44, 55, 66)
            for i in (10, 11, 12, 13)
            for j in range(6)
            for p in [
                (0, 0, 0),
                (20, 0.35, 4),
                (20, 0.35, 5),
                (20, 0.35, 6),
                (20, 0.35, 7),
            ]
        ]
    elif sys.argv[1] == "smooth":
        cases = [
            (seed, i, j, 0, 0.35, *p)
            for seed in (44, 55, 66)
            for i in (8, 9)
            for j in range(6)
            for p in [(0, 0, 0), (20, 0.55, 1), (20, 0.35, 4), (20, 0.35, 5)]
        ]
    elif sys.argv[1] == "pilot":
        cases = [
            (11, i, 2, 0, gap, *p)
            for gap in [0.35, 0.55]
            for p in [(0, 0, 0), (12, 0.3, 0), (12, 0.3, 1), (20, 0.55, 1)]
            for i in range(6)
        ]
    else:
        cases = [
            (seed, i, j, 0, float(sys.argv[2]), *p)
            for seed in (44, 55, 66)
            for i in ((6, 7) if sys.argv[1] == "limit" else (4, 5))
            for j in range(6)
            for p in (
                [(0, 0, 0), (20, 0.55, 1), (20, 0.55, 2), (20, 0.55, 3)]
                if sys.argv[1] == "limit"
                else [(0, 0, 0), (12, 0.3, 0), (12, 0.3, 1), (20, 0.55, 1)]
            )
        ]
    with Pool(4) as pool, open("runs/" + sys.argv[1] + ".jsonl", "x") as f:
        for row in pool.imap(test, cases):
            f.write(json.dumps(row, default=float) + "\n")
            f.flush()
