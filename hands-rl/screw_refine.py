"""Evaluate a static screw fixture with an average of 16 independent position readings."""

import sys
from cap_train import actor, episode, json
from screw import Screw, DIR

if __name__ == "__main__":
    assert "--screw" in sys.argv
    method, seed = sys.argv[1], int(sys.argv[2])
    policy = actor(method, seed)
    task = Screw(readings=16)
    (DIR / "filtered").mkdir(exist_ok=True)
    for noise in [1, 2, 3]:
        task.noise = noise
        rows = [episode(task, i, policy) for i in range(68000, 68100)]
        (DIR / "filtered" / f"{method}_{seed}_{noise}.eval").write_text(
            json.dumps(rows)
        )
        print(noise, sum(r["ok"] for r in rows), flush=True)
