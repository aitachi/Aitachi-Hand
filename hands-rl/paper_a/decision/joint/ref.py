import numpy as np, json, sys
from pathlib import Path


def scores(z, key):
    m = {k: np.array(v).reshape(2, 2, -1, 3) for k, v in z[key].items()}
    pick = (m["valid"][..., 0] + 0.1 * m["valid"][..., 1]).argmax(1)
    return {
        k: v[np.arange(2)[:, None], pick, np.arange(pick.shape[1])]
        for k, v in m.items()
        if k != "valid"
    }


def compare(f):
    z = json.loads(f.read_text())
    net = scores(z, "eval")
    ref = scores(z, "ref")
    return np.array([v[1] - ref[k][0] for k, v in net.items()])


if __name__ == "__main__":
    for key in sys.argv[1:]:
        for alg in ("ppo", "sac", "td3"):
            f = Path(key) / (alg + ".json")
            if f.exists():
                print(key, alg, np.round(compare(f)[:, :, 0].mean(1), 4))
