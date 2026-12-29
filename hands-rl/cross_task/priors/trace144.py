"""First-update audit on a single CPU thread. Run in the corrected control tree."""

import hashlib
import json
import sys
from pathlib import Path

import prior_full as p
from algos.sac import SACTR

torch = p.torch
seed = int(sys.argv[1])
tag = sys.argv[2]
p.ROOT = Path("trace144") / tag / str(seed)
p.train.BASE["sac_tr_delta"] = 0.001
events = []


def record(label, *xs):
    h = hashlib.sha256()
    for x in xs:
        h.update(x.detach().cpu().contiguous().numpy().tobytes())
    events.append([label, h.hexdigest()])


orig = SACTR.update_if_ready


def traced(self):
    if self._n <= 4096:
        record(f"buffer{self._n}", *[x[: self._n] for x in self._buf.values()])
        record("actor", *self.policy_net.parameters())
        record("critic", *self.q1.parameters(), *self.q2.parameters())
        record("rng", torch.get_rng_state())
    return orig(self)


SACTR.update_if_ready = traced
step = torch.optim.Adam.step


def update(self, *args, **kwargs):
    ps = self.param_groups[0]["params"]
    record("grad", *[v.grad for v in ps])
    out = step(self, *args, **kwargs)
    record("after", *ps)
    return out


torch.optim.Adam.step = update
p.job(("walker", "sac_tr", seed, 4160, "cpu"))
assert any(k == "grad" for k, _ in events)
Path(f"trace144_{tag}_{seed}.json").write_text(
    json.dumps([torch.__version__, torch.backends.cpu.get_cpu_capability(), events])
)
