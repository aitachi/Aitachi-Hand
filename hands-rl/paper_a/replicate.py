"""Fresh full PPO seeds after the original test. Use a separate working directory."""

import sys
from pathlib import Path

from fit import fit, tasks, torch
from score import score

if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.set_num_threads = lambda n: None
    jobs = [(t, "ppo", s) for s in range(3201, 3211) for t in tasks]
    for t, m, s in jobs[int(sys.argv[1]) :: 10]:
        fit((t, m, s), "cpu")
        score(Path(f"actors/{t}_{m}_{s}.npz"))
