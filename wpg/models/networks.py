from typing import Optional

import torch as th
import torch.nn as nn


def mlp(sizes, act_cls=nn.ELU):
    layers = []
    for i in range(len(sizes) - 1):
        layers.append(nn.Linear(sizes[i], sizes[i + 1]))
        if i < len(sizes) - 2:
            layers.append(act_cls())
    return nn.Sequential(*layers)


class NoiseCondDetPolicy(nn.Module):
    def __init__(
        self,
        obs_dim,
        act_dim,
        noise_dim=None,
        hidden=[256, 256, 128],
        a_low=None,
        a_high=None,
        activation_fn=nn.ELU,
    ):
        super().__init__()
        self.act_dim = int(act_dim)
        self.noise_dim = int(noise_dim) if noise_dim is not None else int(act_dim)
        self.net = mlp(
            [obs_dim + self.noise_dim] + list(hidden) + [act_dim], act_cls=activation_fn
        )

        self.register_buffer(
            "a_low",
            th.as_tensor(a_low, dtype=th.float32) if a_low is not None else None,
        )
        self.register_buffer(
            "a_high",
            th.as_tensor(a_high, dtype=th.float32) if a_high is not None else None,
        )

    def _squash(self, raw_action: th.Tensor) -> th.Tensor:
        squashed = th.tanh(raw_action)
        if self.a_low is None or self.a_high is None:
            return squashed
        return 0.5 * (squashed + 1.0) * (self.a_high - self.a_low) + self.a_low

    def forward(self, obs: th.Tensor, z: th.Tensor) -> th.Tensor:
        if obs.dim() == 2 and z.dim() == 2:
            x = th.cat([obs, z], dim=-1)
            raw = self.net(x)
            return self._squash(raw)
        if obs.dim() == 3 and z.dim() == 3:
            B, K, _ = obs.shape
            x = th.cat([obs, z], dim=-1).reshape(B * K, -1)
            raw = self.net(x).reshape(B, K, self.act_dim)
            return self._squash(raw)
        raise ValueError(f"Shape mismatch: obs.shape={obs.shape}, z.shape={z.shape}")

    @th.no_grad()
    def act_one(
        self, obs: th.Tensor, z: Optional[th.Tensor] = None, deterministic: bool = True
    ) -> th.Tensor:
        B = obs.shape[0]
        if z is None:
            if deterministic:
                z = th.zeros(B, self.noise_dim, device=obs.device, dtype=obs.dtype)
            else:
                z = th.randn(B, self.noise_dim, device=obs.device, dtype=obs.dtype)
        return self.forward(obs, z)


class SquashedGaussianPolicy(nn.Module):
    def __init__(
        self,
        obs_dim,
        act_dim,
        hidden=[256, 256, 128],
        log_std_init=-0.5,
        a_low=None,
        a_high=None,
        activation_fn=nn.ELU,
    ):
        super().__init__()
        self.net = mlp([obs_dim] + list(hidden), act_cls=activation_fn)
        last = hidden[-1] if len(hidden) else obs_dim
        self.mu = nn.Linear(last, act_dim)
        self.logsd = nn.Linear(last, act_dim)
        nn.init.constant_(self.logsd.bias, float(log_std_init))
        self.register_buffer(
            "a_low",
            th.as_tensor(a_low, dtype=th.float32) if a_low is not None else None,
        )
        self.register_buffer(
            "a_high",
            th.as_tensor(a_high, dtype=th.float32) if a_high is not None else None,
        )

    def forward(self, obs: th.Tensor):
        h = self.net(obs)
        mu = self.mu(h)
        logsd = self.logsd(h).clamp(-20, 2)
        return mu, logsd

    def _squash(self, raw_action: th.Tensor) -> th.Tensor:
        squashed = th.tanh(raw_action)
        if self.a_low is None or self.a_high is None:
            return squashed
        return 0.5 * (squashed + 1.0) * (self.a_high - self.a_low) + self.a_low

    def sample(
        self, obs: th.Tensor, eps: Optional[th.Tensor] = None, deterministic: bool = False
    ):
        mu, logsd = self(obs)
        sd = logsd.exp()
        if deterministic:
            raw = mu
        else:
            eps = th.randn_like(mu) if eps is None else eps
            raw = mu + sd * eps
        return self._squash(raw), mu, logsd, eps

    def set_training_mode(self, mode: bool) -> None:
        self.train(mode)


class QNetwork(nn.Module):
    def __init__(self, obs_dim, act_dim, hidden=[512, 512, 256], activation_fn=nn.ELU):
        super().__init__()
        self.q = mlp([obs_dim + act_dim] + list(hidden) + [1], act_cls=activation_fn)

    def forward(self, s: th.Tensor, a: th.Tensor) -> th.Tensor:
        x = th.cat([s, a], dim=-1)
        return self.q(x).squeeze(-1)
