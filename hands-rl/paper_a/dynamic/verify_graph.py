"""Replay update equivalence tests, independent of measured scores."""

from copy import deepcopy
from unittest.mock import patch

import torch
from algos.sac import SAC
from algos.td3 import TD3
from configs import BASE

from graph import replay_pair, update


def make(cls, device):
    torch.manual_seed(527)
    a = cls(14, 2, device, dict(BASE, sac_buffer=8192, td3_buffer=8192))
    for _ in range(63):
        a.store(
            *(
                torch.randn((64, *shape), device=device)
                for shape in [(14,), (2,), (), (14,), ()]
            )
        )
    return a


def same(a, b, tol):
    for name in ("policy_net", "policy_t", "q1", "q1_t", "q2", "q2_t"):
        if not hasattr(a, name):
            continue
        for x, y in zip(
            getattr(a, name).parameters(), getattr(b, name).parameters(), strict=True
        ):
            torch.testing.assert_close(x, y, rtol=tol, atol=tol)
    if a.kind == "sac":
        torch.testing.assert_close(a.log_alpha, b.log_alpha, rtol=tol, atol=tol)


def reference(cls):
    a = make(cls, "cpu")
    b = deepcopy(a)
    idx = torch.randint(0, a._n, (16, 1024))
    torch.manual_seed(721)
    with patch("torch.randint", side_effect=list(idx)):
        a.update_if_ready()
    torch.manual_seed(721)
    for pair in idx.split(2):
        replay_pair(b, pair)
    same(a, b, 1e-6)
    print(cls.__name__, "16 original updates matched")


def cuda(cls):
    a = make(cls, "cuda")
    b = deepcopy(a)
    # Reproduce graph inputs and replay noise with the same CUDA seed.
    torch.cuda.manual_seed(111)
    for _ in range(3):
        update(a)
    for name in ("opt_q", "opt_pi", "opt_a"):
        if hasattr(b, name):
            g = getattr(b, name).param_groups[0]
            setattr(
                b,
                name,
                torch.optim.Adam(g["params"], lr=g["lr"], capturable=True, fused=True),
            )
    torch.cuda.manual_seed(111)
    for _ in range(3):
        for idx in torch.randint(0, b._n, (16, 1024), device="cuda").split(2):
            replay_pair(b, idx)
    assert int(a.opt_q.state[next(iter(a.q1.parameters()))]["step"]) == 48
    same(a, b, 1e-5)
    print(cls.__name__, "48 graph/eager updates matched")


if __name__ == "__main__":
    torch.set_num_threads(1)
    for cls in SAC, TD3:
        reference(cls)
    if torch.cuda.is_available():
        for cls in SAC, TD3:
            cuda(cls)
