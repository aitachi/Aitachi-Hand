from support import *
import csv
from scipy.stats import t as st

for k, v in json.loads(Path("r7/lock.json").read_text()).items():
    assert hashlib.sha256(Path(k).read_text().encode()).hexdigest() == v
for i, task in enumerate(families):
    seed = 22010000 + i * 100000
    gaps = []
    for b in [0, 1]:
        a = "r7/" + task + str(b)
        z = np.load(a + ".npz")
        g = environment(task, seed, b)
        coeff = t.load(a + ".pt", weights_only=True).repeat(2, 1, 1, 1)
        neural = evaluate_all(g, coeff, seed)[:, :4]
        _, finite, extended = tools_for(b)
        p = (
            z["scores"][..., 0]
            + np.array([0.0, 0.1])[:, None, None] * z["scores"][..., 1]
        ).argmax(1)
        np.testing.assert_array_equal(z["pick"], p)
        v = np.concatenate([neural, finite(g, seed, p), extended(g, seed, p)], 1)
        np.testing.assert_allclose(v, z["data"], atol=2e-6)

        def chosen(q):
            idx = np.argmax(v[0, q : q + 2, :, 0] + 0.1 * v[0, q : q + 2, :, 1], axis=0)
            return v[1:4, q + idx, np.arange(30), 0].astype(float).mean(0)

        gaps.append(chosen(0) - chosen(6))
        if b == 0:
            extension = chosen(6) - chosen(4)
    rows = [r for r in csv.DictReader(open("r7/tests.csv")) if r["task"] == task]
    for r, d in zip(rows, [*gaps, extension, gaps[1] - gaps[0]], strict=True):
        w = st.ppf(1 - 0.025 / 8, 29) * d.std(ddof=1) / np.sqrt(30)
        np.testing.assert_allclose(
            [d.mean(), d.mean() - w, d.mean() + w],
            [float(r[x]) for x in ["net", "lo", "hi"]],
            atol=1e-7,
        )
    print(
        task,
        "all saved coefficients and rule choices replayed, four contrasts reproduced",
    )
