"""Diagnostic only, inspect the single held-out overload and rerun revised controller."""

from shield import make, np, trial

if __name__ == "__main__":
    r = trial((44, 30, 0, 2, 0.35, 4.5, 0, 1, 0.35))
    e = make(28, "hex").pool[28]
    f = e.x[: r["steps"], 29:32]
    peak = f.max(1).argmax()
    print(peak, len(f), f[peak - 4 : peak + 2], e.command[peak] - e.x[peak - 1, :10])
    assert np.isclose(r["peak"], 7.213509252321131)

    early = trial((44, 30, 0, 3, 0.35, 4.5, 0, 1, 0.35))
    print("early", early["peak"], early["sustain"], early["spin"])
