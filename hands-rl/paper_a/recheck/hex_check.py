"""Exploratory exact mesh-distance feedback, with no update to the primary comparison."""

from grip import Pool, bare, json, make, matrix, mj, np, run


def test(k):
    seed, i, stroke, gap, stride = k[:5]
    centering, pinch_gain = k[5:] or (0.0, 6.5)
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
        r = run((seed, "hex", i, 2, [1, 0.4, 0.2, -2, stroke, 0], "geometry"))
        r.update(gap=gap, stride=stride, centering=centering, pinch=pinch_gain)
        return r
    finally:
        engine.advance = old


if __name__ == "__main__":
    with Pool(3) as pool, open("runs/hex_check.jsonl", "x") as f:
        for r in pool.imap(
            test,
            [
                (22, i, s, g, k)
                for s in [0, 1]
                for g in [0.25, 0.45, 0.65]
                for k in [3, 9]
                for i in range(4)
            ],
        ):
            f.write(json.dumps(r, default=float) + "\n")
            f.flush()
