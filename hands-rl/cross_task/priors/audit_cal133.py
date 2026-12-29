"""Hold endpoints fixed and replace only calibration starts. No tuning on these scores."""

import csv
import json
from itertools import combinations

import numpy as np
from audit_transfer131 import D, G, a, ds, load, mix, poses, profiles


def calibration(panel):
    records = json.loads((G / f"cal{panel}.json").read_text())
    assert [k for k, _ in records] == [
        [d, k, i, j]
        for d in ds
        for k in profiles[:2]
        for i in range(8)
        for j in range(3, 6)
    ]
    y = []
    for (d, k, i, j), arms in records:
        assert [p for p, _, _ in arms] == [poses[d], 0, 1]
        v = []
        for _, (t, back, other, peak, pair), runs in arms:
            assert len(runs) == 4
            assert np.isfinite(runs).all()
            for ok, n, spin, f, pairs, steps in runs:
                assert ok in (0, 1)
                assert not ok or (
                    t > 0
                    and not back
                    and not other
                    and peak < 6
                    and pair > 0.001
                    and n == 20
                    and 360 <= spin <= 370
                    and f < 6
                    and pairs >= 2
                    and steps == 4060
                )
            v.append(sum(r[0] for r in runs))
        y.append(v)
    return np.array(y).reshape(3, 2, 8, 3, 3).sum(2)


tables = {128: a[..., 1:].sum((2, 5))}
tables.update({p: calibration(p) for p in (133, 134, 135)})


def audit():
    rows = [
        [
            "batches",
            "test",
            "gate",
            "blind_hits",
            "all_hits",
            "half_hits",
            "cases",
            "vs_blind_pp",
            "vs_random_pp",
            "midrank_of_20",
            "tied_at_cutoff",
        ]
    ]
    effects = []
    for test, name, n in [(131, "transfer131", 4), (132, "repeat132", 3)]:
        b = load(name, profiles, 6, 4, n)[..., 1:]

        def evaluate(score, b=b):
            return np.einsum("dkra,dkiras->dkirs", mix(score)[:, [0, 1, 0, 1]], b)

        cases = []
        for size in (1, 2, 3, 4):
            for keys in combinations(tables, size):
                scores = sum(tables[k] for k in keys)
                prior = scores.sum(2)
                val = (scores.max(-1).sum(2) - prior.max(-1)).ravel()
                order = np.argsort(-val, kind="stable")
                gate = sorted(order[:3])
                no = evaluate(np.repeat(prior[:, :, None, :], 4, 2))
                near = evaluate(scores[:, :, [0, 1, 1, 2]])
                if keys == (128,):
                    assert no.sum() == (459 if test == 131 else 360)
                gains = (near - no).sum((2, 3, 4)).reshape(3, 2, 2).sum(1).ravel()
                all_gates = np.array(
                    [sum(gains[list(g)]) for g in combinations(range(6), 3)]
                )
                assert np.isclose(all_gates.mean(), gains.sum() / 2)
                g = gains[gate].sum()
                rank = (
                    1
                    + (all_gates > g + 1e-8).sum()
                    + 0.5 * (np.isclose(all_gates, g, atol=1e-8, rtol=0).sum() - 1)
                )
                rows.append(
                    [
                        "+".join(map(str, keys)),
                        test,
                        "-".join(str(x) for x in gate),
                        no.sum(),
                        near.sum(),
                        no.sum() + g,
                        no.size,
                        100 * g / no.size,
                        100 * (g - all_gates.mean()) / no.size,
                        rank,
                        int(val[order[2]] == val[order[3]]),
                    ]
                )
                if size == 1 and keys[0] != 128:
                    mask = np.isin(np.arange(6), gate).reshape(3, 2)[
                        :, [0, 1, 0, 1], None, None, None
                    ]
                    cases.append(
                        np.stack(
                            [(near - no) * mask, (near - no) * (mask - 0.5), near - no]
                        )
                    )
                if size in (1, 4):
                    print(rows[-1][:3], np.round(rows[-1][3:], 3))
        # Resample whole newly simulated calibration batches independently of test starts and policies.
        rng = np.random.default_rng(1330 + test)
        c = rng.multinomial(3, [1 / 3] * 3, 30000) / 3
        w = rng.multinomial(6, [1 / 6] * 6, (30000, 3)) / 6
        policy = rng.multinomial(n, [1 / n] * n, 30000) / n
        for j, label in enumerate(("half_vs_blind", "half_vs_random", "all_vs_blind")):
            x = np.array(cases)[:, j].mean((2, 4))
            z = np.einsum("tdin,bt,bdi,bn->b", x, c, w, policy, optimize=True) / 3
            effects.append(
                [test, label, 100 * x.mean(), *np.percentile(100 * z, [2.5, 97.5])]
            )
            print(effects[-1])
    with (D / "effects133.csv").open("w", newline="") as f:
        csv.writer(f, lineterminator="\n").writerows(
            [["panel", "contrast", "pp", "lo", "hi"], *effects]
        )
    with (D / "cal133.csv").open("w", newline="") as f:
        csv.writer(f, lineterminator="\n").writerows(rows)


if __name__ == "__main__":
    audit()
