"""Independent PPO training seeds reserved for the frozen decision comparison."""

import sys

from full import TASKS, fit, torch

if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.set_num_threads = lambda n: None
    jobs = [(t, "ppo", s) for t in TASKS for s in range(3301, 3311)]
    for key in jobs[int(sys.argv[1]) :: int(sys.argv[2])]:
        fit(key, "cpu")
