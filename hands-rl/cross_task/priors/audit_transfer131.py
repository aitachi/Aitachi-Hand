"""Matched supervision, withheld rolling values, fixed contour mapping, equal read budget."""

import csv
import json
from pathlib import Path

import numpy as np

D = Path(__file__).resolve().parent
G = D / "../../geometry"
profiles = ("round", "fillet90", "mild", "fillet85")
ds = (26, 28, 30)
poses = {26: 14, 28: 23, 30: 21}


def load(tag, shapes, starts, bins, n=4):
    a = json.loads((G / (tag + ".json")).read_text())
    assert [k for k, _ in a] == [
        [d, k, i, j]
        for d in ds
        for k in shapes
        for i in range(starts)
        for j in range(bins)
    ]
    out = []
    for (d, k, i, j), arms in a:
        assert [p for p, _, _ in arms] == [poses[d], 0, 1]
        result = []
        for _, (t, back, other, peak, pair), v in arms:
            safe = int(t > 0 and not back and not other and peak < 6 and pair > 0.001)
            assert len(v) == n
            for ok, calls, spin, f, pairs, steps in v:
                assert ok in (0, 1) and np.isfinite([spin, f, peak, pair]).all()
                assert not ok or (
                    safe
                    and 360 <= spin <= 370
                    and f < 6
                    and pairs >= 2
                    and steps == 4060
                    and calls == 20
                )
            result.append([safe, *[r[0] for r in v]])
        out.append(result)
    return np.array(out).reshape(3, 4, starts, bins, 3, n + 1)


a = load("mount128", ("round", "fillet90", "oval", "fillet65"), 8, 6)[:, :2, :, 3:]


def audit(panel):
    tag, n = {131: ("transfer131", 4), 132: ("repeat132", 3)}[panel]
    b = load(tag, profiles, 6, 4, n)[..., 1:]
    rng = np.random.default_rng(panel)
    w = rng.multinomial(6, [1 / 6] * 6, (30000, 3)) / 6
    s = rng.multinomial(n, [1 / n] * n, 30000) / n

    def interval(x):
        avg = x.mean((1, 3))
        t = np.einsum("din,bdi,bn->b", avg, w, s, optimize=True) / 3
        return np.round([100 * x.mean(), *np.percentile(t * 100, [2.5, 97.5])], 4)

    def mix(score):
        m = score == score.max(-1, keepdims=True)
        return m / m.sum(-1, keepdims=True)

    rows = [
        [
            "fit",
            "subset",
            "mode",
            "read_rate",
            "expected_hits",
            "cases",
            "delta_pp",
            "lo",
            "hi",
            "v_random",
            "random_lo",
            "random_hi",
        ]
    ]
    rank = []
    changes = [
        [
            "fit",
            "diam",
            "profile",
            "rolling",
            "selected",
            "blind_weights",
            "linear_weights",
            "change_hits",
        ]
    ]
    for fit, cal in [
        ("approach", a[..., 0]),
        ("endpoint", a[..., 1:].mean(-1)),
        ("even", a[:, :, ::2, ..., 1:].mean(-1)),
        ("odd", a[:, :, 1::2, ..., 1:].mean(-1)),
    ]:
        scores = cal.mean(2)
        blind = scores.mean(2)
        value = scores.max(-1).mean(-1) - blind.max(-1)
        top = np.argsort(-value.ravel(), kind="stable")[:3]
        gate = np.isin(np.arange(6), top).reshape(3, 2)
        for idx in range(6):
            rank.append(
                [
                    fit,
                    ds[idx // 2],
                    profiles[idx % 2],
                    value.ravel()[idx],
                    int(idx in top),
                ]
            )

        def policy(t):
            return np.einsum("dkra,dkiras->dkirs", mix(t)[:, [0, 1, 0, 1]], b)

        no = policy(np.repeat(blind[:, :, None, :], 4, 2))
        near = policy(scores[:, :, [0, 1, 1, 2]])
        raw = np.einsum(
            "rm,dkma->dkra",
            np.array([[6, 4, 0], [2, 8, 0], [0, 8, 2], [0, 4, 6]]),
            scores,
        )
        interp = policy(raw)
        for d, k, r in np.ndindex(3, 4, 4):
            delta = (interp - no)[d, k, :, r].sum()
            if not np.array_equal(mix(blind[d, k % 2]), mix(raw[d, k % 2, r])):
                changes.append(
                    [
                        fit,
                        ds[d],
                        profiles[k],
                        (2.2, 2.4, 2.6, 2.8)[r],
                        int(gate[d, k % 2]),
                        mix(blind[d, k % 2]).tolist(),
                        mix(raw[d, k % 2, r]).tolist(),
                        delta,
                    ]
                )
        select = gate[:, [0, 1, 0, 1], None, None, None]
        for mode, rate, outcome in [
            ("blind", 0, no),
            ("nearest", 1, near),
            ("linear", 1, interp),
            ("target", 0.5, np.where(select, interp, no)),
            ("target_near", 0.5, np.where(select, near, no)),
            ("random", 0.5, (interp + no) / 2),
            ("random_near", 0.5, (near + no) / 2),
        ]:
            for label, ix in [
                ("seen", slice(0, 2)),
                ("transfer", slice(2, 4)),
                ("all", slice(None)),
            ]:
                z = outcome[:, ix]
                random = (
                    (
                        near
                        if mode in ("nearest", "target_near", "random_near")
                        else interp
                    )
                    * rate
                    + no * (1 - rate)
                )[:, ix]
                rows.append(
                    [
                        fit,
                        label,
                        mode,
                        rate,
                        z.sum(),
                        z.size,
                        *interval(z - no[:, ix]),
                        *interval(z - random),
                    ]
                )
    for name, v in [
        (tag, rows),
        (f"switch{panel}", changes),
        (
            f"rank{panel}",
            [["fit", "diameter", "source", "estimated_value", "buy"], *rank],
        ),
    ]:
        with (D / (name + ".csv")).open("w", newline="") as f:
            csv.writer(f, lineterminator="\n").writerows(v)
    print("fixed hits by profile", b.sum((0, 2, 3, 5)))

    # Refit on paired resamples of the calibration starts and policy seeds.
    # The evaluation sample stays fixed to isolate calibration instability.
    check = []
    for _ in range(2000):
        starts = rng.multinomial(8, [1 / 8] * 8, 3)
        policies = rng.multinomial(4, [0.25] * 4)
        score = np.einsum("dkimas,di,s->dkma", a[..., 1:], starts, policies)
        prior = score.sum(2)
        val = score.max(-1).sum(-1) - prior.max(-1)
        order = np.argsort(-val.ravel(), kind="stable")[:3]
        buy = np.isin(np.arange(6), order).reshape(3, 2)[
            :, [0, 1, 0, 1], None, None, None
        ]
        base = policy(np.repeat(prior[:, :, None, :], 4, 2))
        observed = policy(score[:, :, [0, 1, 1, 2]])
        adv = 100 * (observed - base)
        check.append([(buy * adv).mean(), ((buy - 0.5) * adv).mean(), *order])
    with (D / f"refit{panel}.csv").open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["vs_prior", "vs_random", "rank1", "rank2", "rank3"])
        writer.writerows(check)
    print(
        tag,
        "fit sensitivity",
        np.percentile(np.array(check)[:, :2], [2.5, 50, 97.5], axis=0),
    )


if __name__ == "__main__":
    audit(131)
    audit(132)
