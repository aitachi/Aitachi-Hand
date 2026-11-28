"""CPU-friendly learned action chunks and PPO with explicit gradients."""
import numpy as np
from .env import features


def nonlinear(x, weights, bias):
    return np.concatenate((np.ones((*x.shape[:-1], 1)), x, np.tanh(x @ weights + bias)), axis=-1)


class ActionChunk:
    def __init__(self, seed=170, width=96):
        rng = np.random.default_rng(seed)
        self.weights = rng.normal(0, 1.35, (14, width))
        self.bias = rng.uniform(-1, 1, width)

    def hidden(self, x):
        return nonlinear(x, self.weights, self.bias)

    def fit(self, x, action_chunks):
        z = self.hidden(x)
        self.head = np.linalg.solve(z.T @ z + .11 * np.eye(z.shape[1]), z.T @ action_chunks)
        self.center = z.mean(axis=0)
        _, axes = np.linalg.eigh((z - self.center).T @ (z - self.center))
        self.token_axes = axes[:, -8:]

    def predict(self, x):
        return np.clip(self.hidden(x) @ self.head, -1, 1).reshape(3, 2)

    def token(self, x):
        return (self.hidden(x) - self.center) @ self.token_axes


ALGORITHMS = ("ppo", "ppo_kl", "residual_ppo", "rl_token", "mars")
SIGMA = .26
ROLLOUT = 512


class PPO:
    def __init__(self, name, bc, seed):
        self.name, self.bc = name, bc
        self.rng = np.random.default_rng(seed)
        self.residual = name in ("residual_ppo", "rl_token", "mars")
        self.with_token = name in ("rl_token", "mars")
        self.routed = name == "mars"
        input_dim = 8 + 5 + 2 if self.with_token else 14 + 2 * self.residual
        self.w = self.rng.normal(0, 1, (input_dim, 48))
        self.b = self.rng.uniform(-1, 1, 48)
        shape = (2 if self.routed else 1, input_dim + 49, 3)
        self.params = np.zeros(shape)
        self.first = np.zeros(shape)
        self.second = np.zeros(shape)
        self.updates = 0

    def inputs(self, obs):
        x = features(obs)
        reference = self.bc.predict(x)[0] if self.residual else np.zeros(2)
        policy_x = np.r_[self.bc.token(x), x[-5:]] if self.with_token else x
        if self.residual:
            policy_x = np.r_[policy_x, reference]
        route = int(obs[2][-1]) if self.routed else 0
        return nonlinear(policy_x, self.w, self.b), route, reference

    def command(self, reference, sample):
        return np.clip(reference + (.30 if self.residual else 1.) * sample, -1, 1)

    def predict(self, obs):
        z, route, reference = self.inputs(obs)
        return self.command(reference, (z @ self.params[route])[:2])

    def train(self, env, steps):
        obs = env.reset(int(self.rng.integers(2**31)))
        history = []
        for offset in range(0, steps, ROLLOUT):
            buffer = []
            kl = 0.
            for _ in range(min(ROLLOUT, steps - offset)):
                z, route, ref = self.inputs(obs)
                pred = z @ self.params[route]
                sample = pred[:2] + self.rng.normal(0., SIGMA, 2)
                new_obs, reward, done, timeout, info = env.step(self.command(ref, sample))
                boundary = done or timeout
                nz, nr, _ = self.inputs(new_obs)
                bootstrap = 0. if done else float(nz @ self.params[nr, :, 2])
                buffer.append((z, route, sample, pred, reward, boundary, bootstrap, info["success"]))
                obs = env.reset(int(self.rng.integers(2**31))) if boundary else new_obs
            z, route, sample, pred, reward, boundary, boot, success = map(np.asarray, zip(*buffer))
            delta = reward + .98 * boot - pred[:, 2]
            advantage = np.zeros(len(z))
            gae = 0.
            for i in range(len(z)-1, -1, -1):
                gae = delta[i] + .98 * .95 * (1 - int(boundary[i])) * gae
                advantage[i] = gae
            returns = advantage + pred[:, 2]
            advantage = (advantage - advantage.mean()) / (advantage.std() + 1e-8)
            used_epochs = 0
            for _ in range(5):
                for ids in np.array_split(self.rng.permutation(len(z)), max(1, len(z)//64)):
                    self.update(z[ids], route[ids], sample[ids], pred[ids], advantage[ids], returns[ids])
                used_epochs += 1
                means = np.einsum("bi,bic->bc", z, self.params[route])[:, :2]
                kl = float(np.mean(np.sum((means - pred[:, :2])**2, axis=1) / (2 * SIGMA**2)))
                if self.name == "ppo_kl" and kl > .018:
                    break
            history.append(dict(step=offset + len(z), reward=float(reward.mean()), kl=kl,
                                update_epochs=used_epochs, completed=int(success.sum())))
        return history

    def update(self, z, route, sample, old, adv, returns):
        new = np.einsum("bi,bic->bc", z, self.params[route])
        diff = sample - new[:, :2]
        log_ratio = np.sum((sample - old[:, :2])**2 - diff**2, axis=1) / (2 * SIGMA**2)
        ratio = np.exp(np.clip(log_ratio, -20, 20))
        active = np.where(adv >= 0, ratio < 1.20, ratio > .80)
        d_actor = -((ratio * adv * active)[:, None] * diff) / SIGMA**2
        d_value = .5 * (new[:, 2] - returns)
        gradient = np.zeros_like(self.params)
        loss_gradient = np.c_[d_actor, d_value]
        for k in range(len(gradient)):
            mask = route == k
            gradient[k] = z[mask].T @ loss_gradient[mask] / len(z)
        gradient *= min(1., .5 / max(np.linalg.norm(gradient), 1e-12))
        self.updates += 1
        self.first = .9 * self.first + .1 * gradient
        self.second = .999 * self.second + .001 * gradient**2
        m = self.first / (1 - .9**self.updates)
        v = self.second / (1 - .999**self.updates)
        self.params -= .00065 * m / (np.sqrt(v) + 1e-8)
