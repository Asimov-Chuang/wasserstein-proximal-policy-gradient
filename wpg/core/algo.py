import copy
import math
from typing import Optional, Tuple

import numpy as np
import torch as th
import torch.nn as nn
import torch.optim as optim
import gymnasium as gym
from stable_baselines3.common.buffers import ReplayBuffer
from stable_baselines3.common.noise import NormalActionNoise
from stable_baselines3.common.off_policy_algorithm import OffPolicyAlgorithm
from stable_baselines3.common.type_aliases import GymEnv
from stable_baselines3.common.type_aliases import TrainFreq, TrainFrequencyUnit
from stable_baselines3.common.utils import polyak_update

from ..models.networks import NoiseCondDetPolicy, QNetwork
from .entropy import estimate_entropy_hat


class SB3CompatPolicy(th.nn.Module):
    """A thin wrapper so SB3 can call set_training_mode/reset_noise on our actor."""

    def __init__(self, actor: th.nn.Module):
        super().__init__()
        self.actor = actor

    def set_training_mode(self, mode: bool) -> None:
        self.actor.train(mode)

    def reset_noise(self, n_envs: int = 1) -> None:
        return

    def forward(self, *args, **kwargs):
        return self.actor(*args, **kwargs)


class WPGDoubleOffPolicy(OffPolicyAlgorithm):
    def __init__(
        self,
        env: GymEnv,
        noise_dim: Optional[int] = None,
        learning_rate: float = 3e-4,
        buffer_size: int = 1_000_000,
        learning_starts: int = 10_000,
        batch_size: int = 256,
        gamma: float = 0.99,
        tau: float = 5e-3,
        train_freq: Tuple[int, str] | int = (1, "step"),
        gradient_steps: int = 1,
        policy_noise: float = 0,
        actor_hidden=[256, 256, 128],
        critic_hidden=[512, 512, 256],
        activation_fn=nn.ELU,
        log_std_init: float = -0.5,
        eta: float = 1e-3,
        sigma: float = 1e-3,
        n_action_samples: int = 32,
        n_step_td: int = 1,
        ent_sigma: float = 0.0,
        ent_M: int = 32,
        ent_L: int = 8,
        ent_coef: float = 0.0,
        target_update_interval: int = 1,
        device: str = "auto",
        seed: int = 0,
        verbose: int = 1,
        tensorboard_log: Optional[str] = None,
    ):
        if isinstance(train_freq, tuple):
            tf = TrainFreq(
                frequency=int(train_freq[0]),
                unit=TrainFrequencyUnit.STEP
                if str(train_freq[1]).lower() == "step"
                else TrainFrequencyUnit.EPISODE,
            )
        else:
            tf = TrainFreq(frequency=int(train_freq), unit=TrainFrequencyUnit.STEP)

        super().__init__(
            policy=None,
            env=env,
            learning_rate=learning_rate,
            buffer_size=buffer_size,
            learning_starts=learning_starts,
            batch_size=batch_size,
            tau=tau,
            gamma=gamma,
            train_freq=tf,
            gradient_steps=gradient_steps,
            action_noise=(
                NormalActionNoise(
                    mean=np.zeros(env.action_space.shape[0]),
                    sigma=policy_noise * np.ones(env.action_space.shape[0]),
                )
                if policy_noise > 0
                else None
            ),
            replay_buffer_class=ReplayBuffer,
            replay_buffer_kwargs=dict(),
            tensorboard_log=tensorboard_log,
            verbose=verbose,
            device=device,
            seed=seed,
            use_sde=False,
            sde_sample_freq=-1,
            supported_action_spaces=(gym.spaces.Box,),
        )

        self.replay_buffer = ReplayBuffer(
            self.buffer_size,
            self.observation_space,
            self.action_space,
            self.device,
            n_envs=self.n_envs,
        )

        obs_dim = self.observation_space.shape[0]
        act_dim = self.action_space.shape[0]
        low, high = self.action_space.low, self.action_space.high

        self._noise_dim = int(noise_dim) if noise_dim is not None else int(act_dim)

        self.actor = NoiseCondDetPolicy(
            obs_dim,
            act_dim,
            noise_dim=self._noise_dim,
            hidden=actor_hidden,
            a_low=low,
            a_high=high,
            activation_fn=activation_fn,
        ).to(self.device)
        self.actor_target = copy.deepcopy(self.actor).to(self.device)
        self.policy = SB3CompatPolicy(self.actor).to(self.device)

        self.q1 = QNetwork(
            obs_dim, act_dim, hidden=critic_hidden, activation_fn=activation_fn
        ).to(self.device)
        self.q2 = QNetwork(
            obs_dim, act_dim, hidden=critic_hidden, activation_fn=activation_fn
        ).to(self.device)
        self.q1_target = copy.deepcopy(self.q1).to(self.device)
        self.q2_target = copy.deepcopy(self.q2).to(self.device)

        self.actor_opt = optim.Adam(self.actor.parameters(), lr=learning_rate)
        self.q1_opt = optim.Adam(self.q1.parameters(), lr=learning_rate)
        self.q2_opt = optim.Adam(self.q2.parameters(), lr=learning_rate)

        self._eta = float(eta)
        self._sigma = float(sigma)
        self._nS = int(n_action_samples)
        self._nstep = max(1, int(n_step_td))
        self._target_update_interval = int(target_update_interval)
        self._train_calls = 0

        self._ent_sigma = float(ent_sigma)
        self._ent_M = int(ent_M)
        self._ent_L = int(ent_L)
        self._ent_coef = float(ent_coef)
        if self._ent_coef != 0.0 and self._ent_sigma <= 0.0:
            raise ValueError(
                "For entropy regularization, ent_sigma must be > 0 when ent_coef != 0."
            )

        self._log_std_init = float(log_std_init)

    @th.no_grad()
    def predict(self, observation, state=None, episode_start=None, deterministic=True):
        obs_np = np.asarray(observation)
        is_vec = obs_np.ndim > 1
        obs = th.as_tensor(obs_np, device=self.device, dtype=th.float32)
        if not is_vec:
            obs = obs.unsqueeze(0)
        if deterministic:
            z = th.zeros(obs.size(0), self._noise_dim, device=self.device)
        else:
            z = th.randn(obs.size(0), self._noise_dim, device=self.device)
        action = self.actor.act_one(obs, z, deterministic=deterministic)
        action = action.cpu().numpy().astype(np.float32)
        if not is_vec:
            action = action[0]
        return action, state

    def _sample_action(
        self,
        learning_starts: int,
        action_noise: Optional[NormalActionNoise] = None,
        n_envs: int = 1,
    ):
        if self.num_timesteps < learning_starts:
            action = np.array(
                [self.action_space.sample() for _ in range(n_envs)], dtype=np.float32
            )
        else:
            with th.no_grad():
                obs = th.as_tensor(self._last_obs, device=self.device, dtype=th.float32)
                if obs.ndim == 1:
                    obs = obs.unsqueeze(0)
                z = th.randn(obs.size(0), self._noise_dim, device=self.device)
                action = (
                    self.actor.act_one(obs, z, deterministic=False)
                    .cpu()
                    .numpy()
                    .astype(np.float32)
                )
                if getattr(self, "_ent_sigma", 0.0) and float(self._ent_sigma) > 0.0:
                    action = action + float(self._ent_sigma) * np.random.randn(
                        *action.shape
                    ).astype(np.float32)
        if action_noise is not None:
            action = np.clip(
                action + action_noise(), self.action_space.low, self.action_space.high
            ).astype(np.float32)
        if action.ndim == 1:
            action = action.reshape(1, -1)
        return action, action

    def _compute_targets(
        self, next_obs: th.Tensor, rewards: th.Tensor, dones: th.Tensor
    ) -> th.Tensor:
        with th.no_grad():
            B = next_obs.size(0)
            K = self._nS
            zt = th.randn(B, K, self._noise_dim, device=self.device, dtype=th.float32)
            a0 = self.actor_target(next_obs.unsqueeze(1).expand(-1, K, -1), zt)
            s_rep = (
                next_obs.unsqueeze(1)
                .expand(-1, K, -1)
                .reshape(-1, next_obs.size(-1))
            )
            a_rep = a0.reshape(-1, a0.size(-1))
            q1 = self.q1_target(s_rep, a_rep).view(B, K)
            q2 = self.q2_target(s_rep, a_rep).view(B, K)
            q_min = th.minimum(q1, q2).mean(dim=1)
            target = rewards + self.gamma * (1.0 - dones) * q_min
        return target

    def _clip_action_tensor(self, a: th.Tensor) -> th.Tensor:
        low = getattr(self.actor, "a_low", None)
        high = getattr(self.actor, "a_high", None)
        if low is None or high is None:
            return a
        return th.max(th.min(a, high), low)

    @th.no_grad()
    def _estimate_entropy_hat(
        self, obs: th.Tensor, M: Optional[int] = None, L: Optional[int] = None
    ) -> th.Tensor:
        return estimate_entropy_hat(
            actor=self.actor,
            obs=obs,
            noise_dim=self._noise_dim,
            ent_sigma=float(self._ent_sigma),
            ent_M=int(self._ent_M if M is None else M),
            ent_L=int(self._ent_L if L is None else L),
            ent_coef=float(self._ent_coef),
            clip_action_fn=self._clip_action_tensor,
        )

    def train(self, gradient_steps: int, batch_size: int = 64) -> None:
        self._train_calls += 1
        for _ in range(gradient_steps):
            replay_data = self.replay_buffer.sample(
                batch_size, env=self._vec_normalize_env
            )
            obs = th.as_tensor(
                replay_data.observations, device=self.device, dtype=th.float32
            )
            actions = th.as_tensor(
                replay_data.actions, device=self.device, dtype=th.float32
            )
            next_obs = th.as_tensor(
                replay_data.next_observations, device=self.device, dtype=th.float32
            )
            rewards = th.as_tensor(
                replay_data.rewards, device=self.device, dtype=th.float32
            ).squeeze(-1)
            dones = th.as_tensor(
                replay_data.dones, device=self.device, dtype=th.float32
            ).squeeze(-1)

            if getattr(self, "_ent_coef", 0.0) and float(self._ent_coef) != 0.0:
                ent_hat = self._estimate_entropy_hat(obs)
                rewards = rewards - float(self._ent_coef) * ent_hat
                try:
                    self.logger.record(
                        "train/entropy_hat", float(ent_hat.mean().item())
                    )
                    self.logger.record(
                        "train/reward_ent_term",
                        float((-float(self._ent_coef) * ent_hat).mean().item()),
                    )
                except Exception:
                    pass

            with th.no_grad():
                target = self._compute_targets(next_obs, rewards, dones)
            q1_pred = self.q1(obs, actions)
            q2_pred = self.q2(obs, actions)
            q1_loss = nn.functional.mse_loss(q1_pred, target)
            q2_loss = nn.functional.mse_loss(q2_pred, target)
            q_loss = 0.5 * (q1_loss + q2_loss)

            self.q1_opt.zero_grad(set_to_none=True)
            self.q2_opt.zero_grad(set_to_none=True)
            q_loss.backward()
            self.q1_opt.step()
            self.q2_opt.step()

            B = obs.size(0)
            K = self._nS
            z0 = th.randn(B, K, self._noise_dim, device=self.device, dtype=th.float32)

            a0 = self.actor(obs.unsqueeze(1).expand(-1, K, -1), z0)
            a0 = a0.detach().requires_grad_(True)

            s_rep = obs.unsqueeze(1).expand(-1, K, -1).reshape(-1, obs.size(-1))
            a_rep = a0.reshape(-1, a0.size(-1))
            q1_vals = self.q1(s_rep, a_rep).view(B, K)
            q2_vals = self.q2(s_rep, a_rep).view(B, K)
            q_vals = th.minimum(q1_vals, q2_vals)

            grad_Qa = th.autograd.grad(q_vals.sum(), a0, retain_graph=False)[0].detach()

            noise_scale = math.sqrt(2.0 * float(self._sigma) * float(self._eta))
            noise = th.randn_like(grad_Qa) * noise_scale
            target_delta = self._eta * grad_Qa + noise

            a_new = self.actor(obs.unsqueeze(1).expand(-1, K, -1), z0)
            delta = a_new - a0.detach()

            pi_loss = nn.functional.mse_loss(delta, target_delta)
            self.actor_opt.zero_grad(set_to_none=True)
            pi_loss.backward()
            self.actor_opt.step()

        if self._train_calls % self._target_update_interval == 0:
            polyak_update(self.q1.parameters(), self.q1_target.parameters(), self.tau)
            polyak_update(self.q2.parameters(), self.q2_target.parameters(), self.tau)
            polyak_update(self.actor.parameters(), self.actor_target.parameters(), self.tau)

    def _excluded_save_params(self) -> list[str]:
        return ["replay_buffer", "actor_opt", "q1_opt", "q2_opt"]

    def _get_torch_save_params(self):
        return ["actor", "actor_target", "q1", "q2", "q1_target", "q2_target"], []
