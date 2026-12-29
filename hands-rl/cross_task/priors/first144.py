"""Capture first Walker transition batch before any optimizer call."""

import json
import sys
from pathlib import Path

import prior_full as p
from algos.sac import SACTR

seed = int(sys.argv[1])
p.ROOT = Path("first144") / str(seed)
p.train.BASE["sac_tr_delta"] = 0.001


def batch(self):
    assert self._n == 64
    data = {k: x[:64].cpu().tolist() for k, x in self._buf.items()}
    Path(f"first144_{seed}.json").write_text(json.dumps(data, allow_nan=False))
    raise SystemExit(0)


SACTR.update_if_ready = batch
p.job(("walker", "sac_tr", seed, 4160, "cpu"))
