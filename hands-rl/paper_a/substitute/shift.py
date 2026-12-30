from gymrun import tasks, gym, json, episode, np, Path
from multiprocessing import Pool
from analyze import write, ci


def evaluate(j):
    env = gym.make(tasks[j])
    raw = env.unwrapped
    model = raw.model
    orig = [x.copy() for x in [model.geom_friction, model.body_mass, model.dof_damping]]
    step = env.step
    rows = []
    for k in ["normal", "friction", "mass", "damping", "positive", "negative"]:
        model.geom_friction[:] = orig[0] * (0.6 if k == "friction" else 1)
        model.body_mass[:] = orig[1] * (1.25 if k == "mass" else 1)
        model.dof_damping[:] = orig[2] * (0.65 if k == "damping" else 1)
        offset = {"positive": 0.1, "negative": -0.1}.get(k, 0)
        env.step = lambda a: step(
            np.clip(
                a + offset * env.action_space.high,
                env.action_space.low,
                env.action_space.high,
            )
        )
        for s in range(1540, 1560):
            w = np.array(json.load(open(f"runs/gym{j}_{s}.json"))["w"])
            a, b = [episode(env, w, 560000 + s, m, 0) for m in ["adaptive", "full"]]
            rows.append(
                dict(
                    task=tasks[j],
                    condition=k,
                    seed=s,
                    adaptive=a[0],
                    full=b[0],
                    difference=a[0] - b[0],
                    orders=a[1],
                    base_orders=b[1],
                )
            )
    env.close()
    return rows


if __name__ == "__main__":
    with Pool(3) as p:
        rows = sum(p.map(evaluate, range(3, 12)), [])
    write("stress_raw", rows)
    summary = []
    for task in tasks[3:]:
        for k in ["normal", "friction", "mass", "damping", "positive", "negative"]:
            x = [
                r["difference"]
                for r in rows
                if r["task"] == task and r["condition"] == k
            ]
            summary.append(dict(task=task, condition=k, **ci(x)))
    write("stress_new", summary)
