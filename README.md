# WPG-open

Research-oriented WPG (double Q + implicit policy) implementation, refactored from a single-file script into reusable modules with reproducible experiments and config-driven runs.

## Features
- Double Q critics (min for targets)
- Noise-conditioned deterministic policy (implicit policy)
- Plug-in entropy estimation (Gaussian-convolved implicit policy)
- Optional `configs/ppo.yml` architecture injection
- Training/eval logs saved to `results/`

## Installation
```bash
pip install -r requirements.txt
```

## Quick Start (Humanoid-v5)
```bash
python "cli/train.py" --env-id Humanoid-v5 --total-timesteps 1000000 --n-runs 1
```

Or use a config:
```bash
python "cli/train.py" --config "experiments/humanoid.yaml"
```

## Entropy Regularization
Rewards are updated as `reward <- reward - ent_coef * H_hat`.  
For **maximum entropy**, use `ent_coef < 0`.

## Repository Layout
- `wpg/`: algorithm and modules
- `cli/`: training/evaluation entry points
- `configs/`: architecture configs (e.g., `ppo.yml`)
- `experiments/`: reproducible experiment configs
- `scripts/`: convenience scripts
- `results/`: training outputs (do not commit)

