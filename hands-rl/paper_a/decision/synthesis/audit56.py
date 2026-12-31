from grid import *
from scipy.stats import t as st
import csv

for r in [5, 6]:
    for filename, value in json.loads(Path(f"r{r}/lock.json").read_text()).items():
        assert hashlib.sha256(Path(filename).read_text().encode()).hexdigest() == value
    tests = list(csv.DictReader(open(f"r{r}/tests.csv")))
    details = list(csv.DictReader(open(f"r{r}/pairs.csv")))
    for row in tests:

        def arm(k):
            return np.array(
                [
                    float(a["net"])
                    for a in details
                    if a["arm"] == k and a["task"] == row["task"]
                ]
            )

        i, j = row["contrast"].split(" vs ")
        d = arm(i) - arm(j)
        l, h = st.interval(
            1 - 0.05 / len(tests), 29, loc=d.mean(), scale=d.std(ddof=1) / np.sqrt(30)
        )
        np.testing.assert_allclose([l, h], [float(row["lo"]), float(row["hi"])])
    for i, k in enumerate(families):
        seed = (15010000 if r == 5 else 19010000) + i * 100000
        g = setup_triple(k, seed)
        b = t.load(f"r{r}/" + k + ".pt", weights_only=True).repeat(2, 1, 1, 1)
        y = evaluate_all(g, b, seed)
        z = np.load(f"r{r}/" + k + ".npz")
        if r == 6:
            pick = z["pick"]
            np.testing.assert_array_equal(
                (
                    z["scores"][..., 0]
                    + np.array([0.0, 0.1])[:, None, None] * z["scores"][..., 1]
                ).argmax(1),
                pick,
            )
            y = np.concatenate([y[:, :4], gridtrial(g, seed, pick)], 1)
        np.testing.assert_allclose(y, z["data"], atol=2e-6)
        print("PASS", r, k)
        if r != 6:
            continue
        # Post hoc: gates covering the full nominal support can be extended to infinity.
        src = (
            __import__("inspect")
            .getsource(gridtrial)
            .replace("<=price", "<=t.where(price>=.1,1.,price)")
        )
        exec(src.replace("gridtrial", "wide"), globals())
        u = wide(g, seed, pick)
        np.testing.assert_allclose(u[[0, 1, 3]], y[[0, 1, 3], 4:])
        val = y[0].reshape(3, 2, 30, 3)
        choices = (val[..., 0] + 0.1 * val[..., 1]).argmax(1)
        c = choices[2]
        a = np.arange(30)
        delta = u[1:4, c, a, 0] - y[1:4, c + 4, a, 0]
        print(
            "extended gates",
            int((pick[c, a] % 8 == 7).sum()),
            "new T-grid gap",
            float((y[1:4, choices[0], a, 0] - u[1:4, c, a, 0]).mean()),
            flush=True,
        )
        np.save("r6/" + k + "_wide.npy", u)
