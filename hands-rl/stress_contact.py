"""Double the initial pose noise on new paired seeds, without policy selection."""

from train_contact import build, evaluate, policy, json, np, sys, OUT

if __name__ == "__main__":
    assert "--final" in sys.argv
    method, seed = sys.argv[1], int(sys.argv[2])
    if method in ("ppo", "sac"):
        import torch

        torch.set_num_threads(1)
    act = policy(method, seed) if seed else lambda _: np.zeros(6)
    task = build(method)
    task.e.jitter = 2.0
    rows = evaluate(task, act, range(45000, 45100))
    (OUT / f"{method}_{seed}.stress").write_text(json.dumps(rows))
    print(method, seed, sum(r["ok"] for r in rows))
