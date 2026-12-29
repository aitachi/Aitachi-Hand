"""Capture paired replay updates; keep 16 updates x batch 1024 per 64 env steps."""

import torch
from algos.sac import SAC
from algos.td3 import TD3


def replay_pair(agent, indices):
    sac = agent.kind == "sac"
    for j in range(2):
        s, a, r, s2, d = (
            agent._buf[k][indices[j]] for k in ("obs", "act", "rew", "obs2", "done")
        )
        with torch.no_grad():
            if sac:
                a2, lp2 = agent._pi(s2)
            else:
                noise = (agent.policy_noise * torch.randn_like(a)).clamp(
                    -agent.noise_clip, agent.noise_clip
                )
                a2 = (agent.policy_t(s2) + noise).clamp(-1, 1)
            y = torch.cat([s2, a2], -1)
            q = torch.minimum(agent.q1_t(y), agent.q2_t(y)).squeeze(-1)
            if sac:
                q = q - agent.log_alpha.exp() * lp2
            target = r + agent.gamma * (1 - d) * q
        sa = torch.cat([s, a], -1)
        qloss = sum(
            ((net(sa).squeeze(-1) - target) ** 2).mean() for net in (agent.q1, agent.q2)
        )
        agent.opt_q.zero_grad(set_to_none=True)
        qloss.backward()
        agent.opt_q.step()
        if not sac and j == 0:
            continue
        if sac:
            new, lp = agent._pi(s)
            x = torch.cat([s, new], -1)
            val = torch.minimum(agent.q1(x), agent.q2(x)).squeeze(-1)
            loss = (agent.log_alpha.exp() * lp - val).mean()
        else:
            new = agent.policy_net(s).clamp(-1, 1)
            loss = -agent.q1(torch.cat([s, new], -1)).squeeze(-1).mean()
        agent.opt_pi.zero_grad(set_to_none=True)
        loss.backward()
        agent.opt_pi.step()
        pairs = [(agent.q1, agent.q1_t), (agent.q2, agent.q2_t)]
        if sac:
            aloss = -(
                agent.log_alpha.exp() * (lp.detach() + agent.target_entropy)
            ).mean()
            agent.opt_a.zero_grad(set_to_none=True)
            aloss.backward()
            agent.opt_a.step()
        else:
            pairs.append((agent.policy_net, agent.policy_t))
        with torch.no_grad():
            for src, dst in pairs:
                for p, t in zip(src.parameters(), dst.parameters()):
                    t.lerp_(p, agent.tau)
    return qloss.detach()


def update(self):
    if self._steps_collected < self.warmup:
        return None
    if not hasattr(self, "_ix"):
        assert self.batch == 1024 and self.updates_per_step == 16
        assert self.kind == "sac" or self.policy_delay == 2
        for name in ("opt_q", "opt_pi", "opt_a"):
            if hasattr(self, name):
                g = getattr(self, name).param_groups[0]
                setattr(
                    self,
                    name,
                    torch.optim.Adam(
                        g["params"], lr=g["lr"], capturable=True, fused=True
                    ),
                )
        self._ix = torch.empty((2, self.batch), dtype=torch.long, device=self.device)
        self._graph = None
    ids = torch.randint(0, self._n, (16, self.batch), device=self.device)
    if self._graph is None:
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for idx in ids.split(2):
                self._loss = replay_pair(self, idx)
        torch.cuda.current_stream().wait_stream(stream)
        self._graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self._graph):
            self._loss = replay_pair(self, self._ix)
    else:
        for idx in ids.split(2):
            self._ix.copy_(idx)
            self._graph.replay()
    if self._steps_collected % 32768 == 0:
        q = float(self._loss)
        assert torch.isfinite(torch.tensor(q))
        print("STEP", self._steps_collected, q, flush=True)
    return {"updates_per_step": 16}


def install():
    SAC.update_if_ready = update
    TD3.update_if_ready = update
