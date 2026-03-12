from typing import Any, Dict


def _get_env_block(env_id: str, data: Dict[str, Any]) -> Dict[str, Any]:
    if env_id in data:
        return data[env_id]
    if env_id.endswith("-v5"):
        alt = env_id[:-2] + "4"
        if alt in data:
            return data[alt]
    for k in ("mujoco", "classic_control", "box2d"):
        if k in data:
            return data[k]
    return {}


def load_ppo_arch_from_yml(env_id: str, yml_path: str):
    """
    Read RL-Zoo hyperparams/ppo.yml and extract:
      activation_fn, net_arch.pi, net_arch.vf, log_std_init
    """
    import yaml
    import torch.nn as nn

    with open(yml_path, "r") as f:
        data = yaml.safe_load(f)
    block = _get_env_block(env_id, data)
    pk = block.get("policy_kwargs", {})

    if isinstance(pk, str):
        pk = eval(pk)

    activation_fn = pk.get("activation_fn", nn.Tanh)
    log_std_init = pk.get("log_std_init", -0.5)
    net_arch = pk.get("net_arch", None)

    if isinstance(net_arch, dict):
        actor_hidden = list(net_arch.get("pi", [256, 256]))
        critic_hidden = list(net_arch.get("vf", [256, 256]))
    elif isinstance(net_arch, list):
        actor_hidden = critic_hidden = list(net_arch)
    else:
        actor_hidden = [256, 256]
        critic_hidden = [256, 256]

    return dict(
        activation_fn=activation_fn,
        log_std_init=float(log_std_init),
        actor_hidden=actor_hidden,
        critic_hidden=critic_hidden,
    )
