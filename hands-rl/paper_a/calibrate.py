"""Source calibration actors use distinct training seeds."""

import sys

from fit import fit, tasks, torch

torch.set_num_threads(1)
torch.set_num_threads = lambda n: None
for s in (3001, 3002, 3003):
    for t in tasks[int(sys.argv[1]) :: 3]:
        fit((t, "ppo", s), "cpu")
