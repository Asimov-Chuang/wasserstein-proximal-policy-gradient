#!/usr/bin/env bash
set -euo pipefail

python "cli/train.py" --config "experiments/humanoid.yaml"
