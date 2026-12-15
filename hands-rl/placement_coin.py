from envs.coin_v2 import AitachiCoinV2, BEST, controller
import multiprocessing as mp


def evaluate(xy):
    env = AitachiCoinV2(params=(*xy, *BEST[2:]))
    fails = []
    for seed in range(32):
        env.reset(seed=seed)
        while True:
            _, _, done, tr, info = env.step(controller(env))
            if done or tr:
                break
        if not info["is_success"]:
            fails.append([seed, round(info["spin_deg"])])
    print(xy, fails, flush=True)


if __name__ == "__main__":
    with mp.Pool(6) as pool:
        pool.map(
            evaluate,
            [(x, y) for x in [-7, -5.5, -4, -2.5] for y in [-7.5, -6, -4.5, -3]],
        )
