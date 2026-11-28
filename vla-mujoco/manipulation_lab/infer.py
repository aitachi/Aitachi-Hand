"""Load the fitted image/instruction/state action-chunk policy and execute it."""
import argparse
import json
from pathlib import Path

import numpy as np
from .env import Fixture, HORIZON, features
from .policy import ActionChunk

DIRECTIONS = {"向正方向操作": 1, "向反方向操作": -1, "move positive": 1, "move negative": -1}


def load_policy(path):
    model = ActionChunk()
    with np.load(path) as checkpoint:
        for field in ("weights", "bias", "head", "center", "token_axes"):
            setattr(model, field, checkpoint[field])
    return model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("project", choices=("hand", "bimanual"))
    parser.add_argument("instruction", choices=DIRECTIONS)
    parser.add_argument("--seed", type=int, default=900001)
    parser.add_argument("--chunk", type=int, choices=(1, 2, 3), default=1)
    args = parser.parse_args()
    env = Fixture(args.project)
    obs = env.reset(args.seed, DIRECTIONS[args.instruction], ood=True)
    model = load_policy(Path("results") / args.project / "mini_vla.npz")
    actions = []
    for step in range(HORIZON):
        if not actions:
            actions = list(model.predict(features(obs))[:args.chunk])
        obs, _, success, timeout, info = env.step(actions.pop(0))
        if success or timeout:
            break
    print(json.dumps(dict(task=env.task.name, instruction=args.instruction,
                          steps=step + 1, **info), ensure_ascii=False))


if __name__ == "__main__":
    main()
