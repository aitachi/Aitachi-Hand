from cap import Cap, np
import multiprocessing as mp


def probe(pair):
    t = Cap(3)
    t.lead, t.zshift = pair
    n = 0
    for j in range(64000, 64040):
        t.reset(seed=j)
        t.step(np.zeros(4))
        n += int(t.grasp and not t.gaps.any() and not t.bad)
    return pair, n


if __name__ == "__main__":
    with mp.Pool(14) as pool:
        print(
            pool.map(
                probe,
                [
                    (lead, z)
                    for lead in [-0.024, -0.012, 0, 0.012, 0.024, 0.036, 0.048]
                    for z in [-0.001, -0.0005, 0, 0.0005]
                ],
            )
        )
