import gymnasium as gym
import gymnasium_robotics  # noqa: F401
from gymnasium.wrappers import FilterObservation, FlattenObservation
from stable_baselines3.common.monitor import Monitor


def make_env(env_id, seed=0):
    def _f():
        env = gym.make(env_id)

        if isinstance(env.observation_space, gym.spaces.Dict):
            if "observation" in env.observation_space.spaces:
                env = FilterObservation(env, ["observation"])
            env = FlattenObservation(env)

        env = Monitor(env)
        env.reset(seed=seed)
        return env

    return _f
