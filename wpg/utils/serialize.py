import json
import os
from typing import Any


def ensure_dir(p: str) -> None:
    os.makedirs(p, exist_ok=True)


def json_safe(x: Any):
    if isinstance(x, dict):
        return {k: json_safe(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [json_safe(v) for v in x]
    if isinstance(x, type) or callable(x):
        return getattr(x, "__name__", str(x))
    return x


def save_json(path: str, obj: dict) -> None:
    ensure_dir(os.path.dirname(path))
    with open(path, "w") as f:
        json.dump(json_safe(obj), f, indent=2)
