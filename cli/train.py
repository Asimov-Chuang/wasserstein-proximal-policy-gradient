import argparse
import os
import sys

import torch.nn as nn
import yaml
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from wpg.core import WPGDoubleOffPolicy
from wpg.envs import make_env
from wpg.utils import RecorderCallback, ensure_dir, load_ppo_arch_from_yml


def _repo_root() -> str:
    return REPO_ROOT


def _default_ppo_yml() -> str:
    return os.path.join(_repo_root(), "configs", "ppo.yml")


def _apply_config_overrides(args, config_path: str):
    with open(config_path, "r") as f:
        cfg = yaml.safe_load(f) or {}
    for k, v in cfg.items():
        if hasattr(args, k):
            setattr(args, k, v)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=str, default="", help="YAML config overrides.")
    ap.add_argument("--env-id", type=str, default="Pendulum-v1")
    ap.add_argument("--total-timesteps", type=int, default=1_000_000)
    ap.add_argument("--buffer-size", type=int, default=1_000_000)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--gamma", type=float, default=0.99)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--polyak", type=float, default=5e-3)
    ap.add_argument("--n-action-samples", type=int, default=32)
    ap.add_argument("--eta", type=float, default=0.1)
    ap.add_argument("--sigma", type=float, default=1e-4)
    ap.add_argument("--ent-sigma", type=float, default=0.0)
    ap.add_argument("--ent-m", type=int, default=32)
    ap.add_argument("--ent-l", type=int, default=8)
    ap.add_argument(
        "--ent-coef",
        type=float,
        default=0.0,
        help="Reward <- reward - ent_coef * H_hat (max-entropy: ent_coef < 0).",
    )
    ap.add_argument("--learning-starts", type=int, default=10_000)
    ap.add_argument("--gradient-steps", type=int, default=1)
    ap.add_argument("--train-freq", type=int, default=1)
    ap.add_argument("--action-noise", type=float, default=0)
    ap.add_argument("--target-update-interval", type=int, default=1)
    ap.add_argument("--eval-every", type=int, default=2000)
    ap.add_argument("--n-eval-episodes", type=int, default=10)
    ap.add_argument("--device", type=str, default="auto")
    ap.add_argument("--noise-dim", type=int, default=None)

    ap.add_argument("--use-ppo-arch", default=True)
    ap.add_argument("--ppo-yml", type=str, default=_default_ppo_yml())
    ap.add_argument("--normalize", default=False)
    ap.add_argument("--norm-kwargs", type=str, default="")
    ap.add_argument("--n-runs", type=int, default=5)
    ap.add_argument("--n-envs", type=int, default=1)
    ap.add_argument(
        "--results-root",
        type=str,
        default=os.path.join(_repo_root(), "results"),
    )

    args = ap.parse_args()
    if args.config:
        _apply_config_overrides(args, args.config)

    arch = dict(
        activation_fn=nn.Tanh,
        actor_hidden=[256, 256],
        critic_hidden=[256, 256],
        log_std_init=-0.5,
    )

    if args.use_ppo_arch:
        try:
            arch = load_ppo_arch_from_yml(args.env_id, args.ppo_yml)
        except Exception as e:
            print(
                f"[Warn] Failed to load {args.ppo_yml} for {args.env_id}: {e}. Falling back to defaults."
            )
    print(arch)

    nk = {}
    if args.normalize and args.norm_kwargs:
        import ast

        nk = ast.literal_eval(args.norm_kwargs)
        assert isinstance(nk, dict), "--norm-kwargs must be a dict-like string"

    for run_idx in range(1, args.n_runs + 1):
        print(f"========== RUN {run_idx}/{args.n_runs} ==========")

        train_env_fns = [
            make_env(args.env_id, seed=1000 * run_idx + i) for i in range(args.n_envs)
        ]
        env = DummyVecEnv(train_env_fns)

        eval_env_fns = [
            make_env(args.env_id, seed=2000 * run_idx + i) for i in range(args.n_envs)
        ]
        eval_env = DummyVecEnv(eval_env_fns)

        if args.normalize:
            env = VecNormalize(env, **nk)
            eval_env = VecNormalize(
                eval_env,
                training=False,
                norm_obs=nk.get("norm_obs", True),
                norm_reward=False,
                clip_obs=nk.get("clip_obs", 10.0),
            )

        model = WPGDoubleOffPolicy(
            env=env,
            learning_rate=args.lr,
            buffer_size=args.buffer_size,
            learning_starts=args.learning_starts,
            batch_size=args.batch_size,
            gamma=args.gamma,
            tau=args.polyak,
            train_freq=(args.train_freq, "step"),
            gradient_steps=args.gradient_steps,
            policy_noise=args.action_noise,
            actor_hidden=arch["actor_hidden"],
            critic_hidden=arch["critic_hidden"],
            activation_fn=arch["activation_fn"],
            log_std_init=arch["log_std_init"],
            eta=args.eta,
            sigma=args.sigma,
            n_action_samples=args.n_action_samples,
            ent_sigma=args.ent_sigma,
            ent_M=args.ent_m,
            ent_L=args.ent_l,
            ent_coef=args.ent_coef,
            n_step_td=1,
            target_update_interval=args.target_update_interval,
            noise_dim=args.noise_dim,
            verbose=0,
            device=args.device,
        )

        run_dir = os.path.join(args.results_root, args.env_id, f"RUN{run_idx}")
        ensure_dir(run_dir)
        record_path = os.path.join(run_dir, "record.json")

        cb = RecorderCallback(
            eval_env=eval_env,
            eval_freq_steps=args.eval_every,
            n_eval_episodes=args.n_eval_episodes,
            record_path=record_path,
            save_best_to=run_dir,
            deterministic=True,
            verbose=1,
        )
        cb.model = model
        cb.init_payload(
            args.env_id,
            cfg={
                "run_index": run_idx,
                "lr": args.lr,
                "batch_size": args.batch_size,
                "gamma": args.gamma,
                "eta": args.eta,
                "sigma": args.sigma,
                "n_action_samples": args.n_action_samples,
                "arch": arch,
                "double_q": True,
                "Noise-Dim": args.noise_dim,
                "n_envs": args.n_envs,
            },
        )
        cb.on_training_start()

        model.learn(
            total_timesteps=args.total_timesteps,
            log_interval=10,
            callback=lambda _locals, _globals: (
                cb.on_step(_locals.get("infos", [])) or True
            ),
        )
        cb.on_training_end()

        env.close()
        eval_env.close()
        print(f"[Done] Run {run_idx} results saved to: {run_dir}")


if __name__ == "__main__":
    main()
