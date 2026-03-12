import argparse
import os
import sys

from stable_baselines3.common.evaluation import evaluate_policy
from stable_baselines3.common.vec_env import DummyVecEnv

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from wpg.core import WPGDoubleOffPolicy
from wpg.envs import make_env


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--env-id", type=str, default="Pendulum-v1")
    ap.add_argument("--model-path", type=str, required=True)
    ap.add_argument("--n-eval-episodes", type=int, default=10)
    ap.add_argument("--n-envs", type=int, default=1)
    args = ap.parse_args()

    eval_env_fns = [
        make_env(args.env_id, seed=2000 + i) for i in range(args.n_envs)
    ]
    eval_env = DummyVecEnv(eval_env_fns)

    if not os.path.exists(args.model_path):
        raise FileNotFoundError(args.model_path)

    model = WPGDoubleOffPolicy.load(args.model_path, env=eval_env)
    rewards, lengths = evaluate_policy(
        model,
        eval_env,
        n_eval_episodes=args.n_eval_episodes,
        deterministic=True,
        return_episode_rewards=True,
    )

    print(
        f"[Eval] mean={sum(rewards)/len(rewards):.2f} "
        f"episodes={len(rewards)}"
    )

    eval_env.close()


if __name__ == "__main__":
    main()
