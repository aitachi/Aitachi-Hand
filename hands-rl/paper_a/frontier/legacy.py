"""Frozen A151 network on identical held-out paths. No changes to its decisions."""

import hashlib
from pathlib import Path

import numpy as np

BASE = Path(__file__).resolve().parents[1]
if __name__ == "__main__":
    import importlib.util
    import json

    from evaluate import sample
    from motors_new import load
    from train import t

    spec = importlib.util.spec_from_file_location("earlier", BASE / "triage/train.py")
    previous = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(previous)
    t.set_default_device("cuda")
    lib = load()
    c = json.loads((BASE / "triage/runs/fit10.json").read_text())["config"]
    net = previous.network(c)
    with np.load(BASE / "triage/runs/net10.npz") as f:
        net.load_state_dict({k: t.as_tensor(f[k]) for k in net.state_dict()})
    with t.no_grad():
        for d, l in np.ndindex(4, 2):
            z = sample(lib, 512, 1430000 + d * 100 + l, d, l)
            actions = previous.decide(net, z, c)
            np.savez_compressed(
                f"runs/legacy{d}{l}.npz",
                a=actions.cpu().numpy().astype(np.uint8),
                digest=hashlib.sha256(z["y"].cpu().numpy().tobytes()).hexdigest(),
            )
