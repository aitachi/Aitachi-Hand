from pathlib import Path
import json
import numpy as np


def key(z):
    x = np.asarray(z["rows"])[1:4]
    return (
        int(((x[:, 0] > 0) & (x[:, 1] >= 0) & (x[:, 2] > 0)).sum()),
        x[:, 0].mean(),
        -z["i"],
    )


assert all(Path(f"runs/review{i}.md").is_file() for i in range(1, 21))
z = max([json.load(open(f"runs/fit{i}.json")) for i in range(1, 21)], key=key)
print(z["i"], z["config"])
Path("lock.json").write_text(json.dumps(z, indent=2))
