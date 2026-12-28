"""Windows controller-only wall time: includes every refresh, excludes the plant."""

import platform
from time import perf_counter_ns

from five import OUT, SHAPES, Candidate, write


class Timed(Candidate):
    def adjust(self, e, i, q):
        if i % 18 or e.i >= 3900:
            return super().adjust(e, i, q)
        start = perf_counter_ns()
        result = super().adjust(e, i, q)
        self.samples.append((perf_counter_ns() - start) / 1e6)
        return result


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    data = []
    for s in SHAPES:
        for n in range(3):
            t = Timed("1")
            t.samples = []
            v = t.run((28, 0, 34000000 + n, 20, "cal", "predict", s))
            data.append({"case": v["case"], "samples_ms": t.samples})
    write(OUT / "timing.json", {"platform": platform.system(), "data": data})
