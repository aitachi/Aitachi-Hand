from engine import *
import screen, fee, sensor
from stats2 import select
from scipy.stats import t as student
import csv

for stage in ["r1", "r2", "r3"]:
    for k, v in json.loads(Path(stage + "/lock.json").read_text()).items():
        assert hashlib.sha256(Path(k).read_text().encode()).hexdigest() == v


def load(g, file):
    p = Path(file + ".json")
    z = json.loads(p.read_text())
    assert z["steps"] == 602112
    g["pi"] = g["Net"](7)
    g["pi"].load_state_dict(t.load(file + ".pt", weights_only=True))
    return z["seed"]


def check(v, r):
    np.testing.assert_allclose(v, r, atol=3e-5, rtol=1e-5)


for u in [4, 12]:
    g = prepare(screen.groups, 10, 0, u)
    seed = load(g, f"r1/sac{u}")
    z = np.load(f"r1/eval{u}.npy")
    for j, k in enumerate(screen.tasks + screen.prices):
        g["fixed"] = None if j < 7 else k
        for q, fn in enumerate(
            ["net", lambda x: (0.5 * x[:, :, 3:4] * x[:, :, 4:5]).clamp(0, 1)]
        ):
            check(
                evaluate(g, k if j < 7 else "source", fn, 9101000 + min(j, 7), 2000),
                z[j, q],
            )
    del g
print("PASS screen", flush=True)
for alg in ["sac", "td3"]:
    g = prepare(fee.groups, 20, 0, 12, fee.fee, alg)
    seed = load(g, "r2/" + alg)
    z = np.load("r2/" + alg + ".npy")
    for j, k in enumerate(["valid"] + screen.tasks):
        for q, fn in enumerate(
            [
                "net",
                lambda x: (
                    g["arms"]([0.5, 1.0] * 4) * x[:, :, 3:4] * x[:, :, 4:5]
                ).clamp(0, 1),
            ]
        ):
            check(evaluate(g, k, fn, seed + 1000000 + j, 3000), z[j, q])
    del g
print("PASS fee", flush=True)
for task in sensor.families:
    for alg in sensor.algorithms:
        name = f"r3/{task}_{alg}"
        g = sensor.make(task, alg, 0)
        seed = load(g, name)
        check(sensor.test(g, seed), np.load(name + ".npy"))
        del g
print("PASS delivery", flush=True)
for stage in ["r2", "r3"]:
    vals = {}
    for row in csv.DictReader(open(stage + "/pairs.csv")):
        vals.setdefault((row["algorithm"], row["method"]), []).append(float(row["net"]))
    rows = list(csv.DictReader(open(stage + "/tests.csv")))
    for row in rows:
        a, b = row["contrast"].split(" vs ")
        d = np.array(vals[row["algorithm"], a]) - vals[row["algorithm"], b]
        low, high = student.interval(
            1 - 0.05 / len(rows),
            len(d) - 1,
            loc=d.mean(),
            scale=d.std(ddof=1) / np.sqrt(len(d)),
        )
        check([d.mean(), low, high], [float(row[k]) for k in ["net", "lo", "hi"]])
print("PASS paired summaries")
import repeat

for task in sensor.families:
    g = repeat.model(task, 0)
    seed = load(g, "r4/" + task)
    check(repeat.trial(g, seed), np.load("r4/" + task + ".npy"))
    del g
for k, v in json.loads(Path("r4/lock.json").read_text()).items():
    assert hashlib.sha256(Path(k).read_text().encode()).hexdigest() == v
tests = list(csv.DictReader(open("r4/tests.csv")))
details = list(csv.DictReader(open("r4/pairs.csv")))
for row in tests:

    def arm(k):
        return np.array(
            [
                float(r["net"])
                for r in details
                if r["arm"] == k and r["task"] == row["task"]
            ]
        )

    d = arm("full") - arm(row["reference"])
    l, h = student.interval(0.995, 29, loc=d.mean(), scale=d.std(ddof=1) / np.sqrt(30))
    check([l, h], [float(row["lo"]), float(row["hi"])])
print("PASS replication")
