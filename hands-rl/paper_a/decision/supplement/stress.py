from lag import value, expected, save, t, g, np, student


def sample(seed, shape):
    return t.stack(
        [
            t.randn(
                shape,
                device="cuda",
                generator=t.Generator(device="cuda").manual_seed(seed + i),
            )
            for i in range(128)
        ]
    )


def calibrate(x, v, next_x):
    return (
        ((next_x - 0.84 * x) / (0.07 + 0.26 * v.abs())).square().mean(1, keepdim=True)
    )


def simulate(e, k, estimate, d):
    x = e[:, 0, :, 0, None].erf()
    v = e[:, 0, :, 1].erf()
    total = 0
    orders = []
    for j in range(12):
        worth = value(v, d, j, True) + 0.04
        buy = t.stack(
            [
                worth > 0.04,
                worth * estimate > 0.04,
                (0.96 * expected(v, 0) * estimate > 0.04) & (j + d < 12),
                t.zeros_like(v, dtype=t.bool),
                worth * k * k > 0.04,
            ],
            2,
        ).double()
        orders.append(buy)
        received = orders[j - d] if j >= d else t.zeros_like(buy)
        x = (
            0.84 * x
            + k
            * (0.07 + 0.26 * v.abs())[:, :, None]
            * (1 - 0.8 * received)
            * e[:, j, :, 2, None]
        )
        total -= g**j * (x.square() + 0.04 * buy)
        x = x.clip(-1.5, 1.5)
        v = (0.75 * v + 0.19 * e[:, j, :, 3]).clip(-1.5, 1.5)
    n = t.stack(orders).sum(0)
    assert n.max() <= 12 - d
    return (
        t.stack(
            [
                total.mean(1),
                n.mean(1),
                total.topk(205, dim=1, largest=False).values.mean(1),
            ],
            2,
        )
        .cpu()
        .numpy()
    )


if __name__ == "__main__":
    raw = []
    results = []
    c = sample(78100000, (64, 3))
    x, v = c[:, :, 0].erf(), c[:, :, 1].erf()
    e = sample(77100000, (12, 2048, 4))
    for k in [0.5, 1.0, 1.5]:
        next_x = (0.84 * x + k * (0.07 + 0.26 * v.abs()) * c[:, :, 2]).clip(-1.5, 1.5)
        estimate = calibrate(x, v, next_x)
        for d in [1, 3, 6]:
            z = simulate(e, k, estimate, d)
            if k == 1:
                assert np.array_equal(z[:, 0], z[:, 4])
            for j, key in enumerate(
                ["stale", "calibrated", "myopic", "never", "known"]
            ):
                for i, row in enumerate(z[:, j]):
                    raw.append([k, d, i, key, estimate[i, 0].item(), *row])
            diff = z[:, 1] - z[:, 0]
            delta = diff[:, 0]
            h = student.ppf(1 - 0.05 / 12, 127) * delta.std(ddof=1) / np.sqrt(128)
            results.append(
                [
                    k,
                    d,
                    delta.mean(),
                    delta.mean() - h,
                    delta.mean() + h,
                    *diff.mean(0)[1:],
                    *(z[:, 1:2, 0] - z[:, 2:, 0]).mean(0),
                    estimate.mean().item(),
                ]
            )
    save(
        "stress_blocks.csv",
        "scale delay block rule estimated_variance_ratio net orders tail",
        raw,
    )
    save(
        "stress.csv",
        "scale delay change low high orders_delta tail_delta vs_myopic vs_never vs_known mean_estimate",
        results,
    )
    print(np.round(results, 6))
