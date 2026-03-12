import math
from typing import Optional

import torch as th


@th.no_grad()
def estimate_entropy_hat(
    actor,
    obs: th.Tensor,
    noise_dim: int,
    ent_sigma: float,
    ent_M: int,
    ent_L: int,
    ent_coef: float,
    clip_action_fn,
) -> th.Tensor:
    """
    Plug-in Monte Carlo estimator of H(pi(.|s)) for the Gaussian-convolved implicit policy:
      a = g_theta(s, z) + ent_sigma * eps,     z ~ N(0, I), eps ~ N(0, I)
      pi(a|s) = E_z[ phi_sigma(a - g_theta(s,z)) ]
      pi_hat_M(a|s) = (1/M) sum_j phi_sigma(a - g_theta(s,z_j))
      H_hat = -(1/L) sum_i log pi_hat_M(a_i|s),  a_i ~ pi(.|s)
    """
    if ent_coef == 0.0:
        return th.zeros(obs.size(0), device=obs.device, dtype=obs.dtype)

    sigma = float(ent_sigma)
    if sigma <= 0.0:
        return th.zeros(obs.size(0), device=obs.device, dtype=obs.dtype)

    B = obs.size(0)
    M = max(1, int(ent_M))
    L = max(1, int(ent_L))

    zM = th.randn(B, M, noise_dim, device=obs.device, dtype=obs.dtype)
    muM = actor(obs.unsqueeze(1).expand(-1, M, -1), zM)  # [B,M,A]

    zL = th.randn(B, L, noise_dim, device=obs.device, dtype=obs.dtype)
    muL = actor(obs.unsqueeze(1).expand(-1, L, -1), zL)  # [B,L,A]
    eps = th.randn_like(muL)
    aL = clip_action_fn(muL + sigma * eps)  # [B,L,A]

    diff = aL.unsqueeze(2) - muM.unsqueeze(1)  # [B,L,M,A]
    d2 = (diff * diff).sum(dim=-1)  # [B,L,M]
    act_dim = aL.size(-1)
    log_norm = -0.5 * act_dim * math.log(2.0 * math.pi * (sigma**2))
    log_phi = log_norm - 0.5 * d2 / (sigma**2)

    log_pi_hat = th.logsumexp(log_phi, dim=2) - math.log(M)
    H_hat = -log_pi_hat.mean(dim=1)
    return H_hat
