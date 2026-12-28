"""Fast contact feedback exploratory panel. Custom sampling time."""

from nx_control import Trial
from rx_hex import OUT, Distance, Pool, np, shaped, table, write


class Tactile(Distance):
    def __init__(self, v):
        super().__init__()
        self.vv = v

    def adjust(self, e, i, q):
        extra, gain, rate, delay = self.vv
        if e.i >= 3900:
            return q
        ix = e.i if e.i < 300 else 300 + i
        n = max(0, e.i - delay)
        if n:
            f = e.x[n - 1, 29:32]
            expected = 0.7 if e.i < 300 else 1.0
            self.press = np.clip(self.press + rate * (expected - f), -0.12, 0.24)
        if e.i > 299:
            phases = (i / 180 + np.arange(3) / 3) % 1
            active = (phases < 0.695) | (phases > 0.95)
            self.press *= active
        else:
            active = min(1, e.i / 55)
        yaw = self.yaw + (np.radians(e.x[n - 1, 41]) if n else 0.0)
        a = np.degrees(yaw) / 2
        j = int(np.floor(a))
        h = self.grid[ix, j % 30] * (1 - (a - j)) + self.grid[ix, (j + 1) % 30] * (
            a - j
        )
        return q + self.G[ix] @ (h * gain - 0.001 * (self.press + extra) * active)

    def reset(self, d, j, seed, lag, kind, hint, shape):
        self.press = np.zeros(3)
        self.grid = table(d, j)
        self.yaw = np.random.default_rng(seed).uniform(-np.pi, np.pi)
        from rx_control import mapping

        self.G = mapping(d, j)[1]
        shaped(d, shape).adjust = self.adjust
        return Trial.reset(self, d, j, seed, lag, kind, hint, shape)

    def step(self, a, mode="policy"):
        return Trial.step(self, a, mode)


def run(job):
    v, i = job
    try:
        return Tactile(v).run((28, 0, 23800000 + i, 20, "cal", "predict", "hex"))
    finally:
        shaped(28, "hex").adjust = None


if __name__ == "__main__":
    table(28, 0)
    with Pool(12) as pool:
        rows = []
        for rate in [0, 0.003, 0.015]:
            for delay in [1, 10]:
                for extra in [0, 0.08, 0.16]:
                    v = (extra, 1, rate, delay)
                    r = pool.map(run, [(v, i) for i in range(16)])
                    rows.append([v, r])
                    print(
                        v,
                        sum(t["ok"] for t in r),
                        max(t["spin"] for t in r),
                        flush=True,
                    )
        write(OUT / "tactile.json", rows)
