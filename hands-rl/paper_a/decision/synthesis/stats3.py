from stats2 import *

tasks = ["pendulum", "cart"]
algs = ["ppo", "sac", "td3"]
cases = [a + "_" + b for a in tasks for b in algs]
if __name__ == "__main__":
    report(
        "r3",
        ["plain", "receipt", "weak", "null", "constant"],
        ["nominal", "expensive", "fast"],
        cases,
        [(1, 0), (1, 4)],
    )
    for k in cases:
        a = np.load("r3/" + k + ".npy")
        assert np.allclose(a[:, 0, :2], a[:, 0, 6:], atol=1e-6)
