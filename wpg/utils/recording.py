import os
import time
from typing import Optional

import numpy as np
from stable_baselines3.common.evaluation import evaluate_policy as sb3_evaluate_policy

from .serialize import ensure_dir, save_json


class RecorderCallback:
    """
    Periodically evaluate, save best, and persist JSON log.
    """

    def __init__(
        self,
        eval_env,
        eval_freq_steps: int,
        n_eval_episodes: int,
        record_path: str,
        save_best_to: Optional[str],
        deterministic: bool = True,
        verbose: int = 1,
    ):
        self.model = None  # will be set by caller
        self.eval_env = eval_env
        self.eval_freq_steps = max(1, int(eval_freq_steps))
        self.n_eval_episodes = int(n_eval_episodes)
        self.record_path = record_path
        self.save_best_to = save_best_to
        self.deterministic = bool(deterministic)
        self.verbose = int(verbose)
        self.last_eval_step = 0
        self.best_mean = -float("inf")
        self.payload = {
            "env_id": None,
            "algo": "WPG-double",
            "start_time": time.time(),
            "eval": [],
            "episodes": [],
            "config": {},
        }

    def init_payload(self, env_id: str, cfg: dict):
        self.payload["env_id"] = env_id
        self.payload["config"] = cfg
        save_json(self.record_path, self.payload)

    def on_training_start(self):
        self.last_eval_step = 0
        self.best_mean = -float("inf")
        save_json(self.record_path, self.payload)

    def on_step(self, infos):
        if isinstance(infos, (list, tuple)):
            for info in infos:
                ep = info.get("episode")
                if ep is not None:
                    self.payload["episodes"].append(
                        {
                            "timesteps": int(self.model.num_timesteps),
                            "reward": float(ep.get("r", 0.0)),
                            "length": int(ep.get("l", 0)),
                        }
                    )

        if (self.model.num_timesteps - self.last_eval_step) >= self.eval_freq_steps:
            self.last_eval_step = self.model.num_timesteps
            episode_rewards, episode_lengths = sb3_evaluate_policy(
                self.model,
                self.eval_env,
                n_eval_episodes=self.n_eval_episodes,
                deterministic=self.deterministic,
                render=False,
                return_episode_rewards=True,
            )

            mean_r = float(np.mean(episode_rewards))
            std_r = float(np.std(episode_rewards))

            entry = {
                "timesteps": int(self.model.num_timesteps),
                "episode_rewards": [float(r) for r in episode_rewards],
                "episode_lengths": [int(l) for l in episode_lengths],
                "mean_reward": mean_r,
                "std_reward": std_r,
                "best_mean_reward": float(max(self.best_mean, mean_r)),
            }
            self.payload["eval"].append(entry)

            if mean_r > self.best_mean:
                self.best_mean = mean_r
                if self.save_best_to:
                    ensure_dir(self.save_best_to)
                    self.model.save(os.path.join(self.save_best_to, "best_model"))

            save_json(self.record_path, self.payload)
            if self.verbose:
                print(
                    f"[Eval] step={self.model.num_timesteps} "
                    f"mean={mean_r:.2f}±{std_r:.2f} best={self.best_mean:.2f}"
                )

    def on_training_end(self):
        end = time.time()
        self.payload["end_time"] = end
        self.payload["total_training_time_sec"] = float(
            end - self.payload["start_time"]
        )
        save_json(self.record_path, self.payload)
