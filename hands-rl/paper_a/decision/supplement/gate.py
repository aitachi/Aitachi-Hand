from stress import simulate, calibrate, sample, save, student, np
from scipy.stats import chi2

c = sample(79100000, (64, 3))
x, v = c[:, :, 0].erf(), c[:, :, 1].erf()
e = sample(80100000, (12, 2048, 4))
raw = []
summary = []
lo, hi = chi2.ppf([0.025, 0.975], 64) / 64
for k in [0.5, 0.75, 1.0, 1.25, 1.5]:
    next_x = (0.84 * x + k * (0.07 + 0.26 * v.abs()) * c[:, :, 2]).clip(-1.5, 1.5)
    estimate = calibrate(x, v, next_x)
    active = ((estimate < lo) | (estimate > hi)).cpu().numpy()
    batches = []
    for d in [1, 3, 6]:
        z = simulate(e, k, estimate, d)
        gated = np.where(active, z[:, 1], z[:, 0])
        group = np.stack([z[:, 0], z[:, 1], gated, z[:, 4]], 1)
        batches.append(group)
        for j, rule in enumerate(["stale", "raw", "gate", "known"]):
            for i, row in enumerate(group[:, j]):
                raw.append(
                    [k, d, i, rule, estimate[i, 0].item(), int(active[i, 0]), *row]
                )
    avg = np.mean(batches, axis=0)
    ref = 1 if k == 1 else 0
    delta = avg[:, 2] - avg[:, ref]
    radius = student.ppf(1 - 0.05 / 10, 127) * delta[:, 0].std(ddof=1) / np.sqrt(128)
    summary.append(
        [
            k,
            "raw" if ref else "stale",
            active.mean(),
            delta[:, 0].mean(),
            delta[:, 0].mean() - radius,
            delta[:, 0].mean() + radius,
            *delta[:, 1:].mean(0),
            *(avg[:, 2:3, 0] - avg[:, :2, 0]).mean(0),
        ]
    )
save("gate_blocks.csv", "scale delay block rule estimate active net orders tail", raw)
save(
    "gate.csv",
    "scale reference activation diff low high order_delta tail_delta vs_stale vs_raw",
    summary,
)
print("mean vs raw", np.mean([row[-1] for row in summary]))
