"""
Loading a system adapter and publishing its encoding sizes to the RL core.

A system adapter is a Python module that exposes

    SPEC          : dict with at least ``state_dim`` and ``state_action_dim``; optional ``constraint_index``,
                    ``processing_time_index``, ``batchable_index``, ``batch_max_index``, ``batch_max_scale``,
                    ``reward_norm`` (path of the reward normalization JSON).
    build_system  : builder used by ``simulate.py`` (see ``sim/worker.py``).

It is referenced as ``package.module`` or ``package.module:build_system``.
"""

from __future__ import annotations

import importlib
import os
import sys
from typing import Any

_ENV_KEYS = {
    "state_action_dim": "EDRL_STATE_ACTION_DIM",
    "state_dim": "EDRL_STATE_DIM",
    "constraint_index": "EDRL_CONSTRAINT_INDEX",
    "processing_time_index": "EDRL_PROCESSING_TIME_INDEX",
    "batchable_index": "EDRL_BATCHABLE_INDEX",
    "batch_max_index": "EDRL_BATCH_MAX_INDEX",
    "batch_max_scale": "EDRL_BATCH_MAX_SCALE",
}


def system_module_name(system: str) -> str:
    return system.split(":", maxsplit=1)[0]


def load_system_spec(system: str, system_args: list[str] | None = None) -> dict[str, Any]:
    """Import the adapter module and return its SPEC (``get_spec(system_args)`` if the adapter defines one)."""

    module = importlib.import_module(system_module_name(system))
    if hasattr(module, "get_spec"):
        spec = module.get_spec(system_args or [])
    elif hasattr(module, "SPEC"):
        spec = module.SPEC
    else:
        raise AttributeError(f"System module {system!r} defines neither SPEC nor get_spec().")
    for key in ("state_dim", "state_action_dim"):
        if key not in spec:
            raise KeyError(f"System SPEC of {system!r} is missing {key!r}.")
    return dict(spec)


def apply_system_spec(spec: dict[str, Any]) -> None:
    """
    Publish the encoding sizes through environment variables (inherited by worker processes).

    Must run before ``framework.encoder`` is imported. Raises if the encoder was already imported with
    different sizes, which would otherwise silently build networks of the wrong width.
    """

    values = {
        "state_action_dim": int(spec["state_action_dim"]),
        "state_dim": int(spec["state_dim"]),
        "constraint_index": int(spec.get("constraint_index", -1)),
        "processing_time_index": int(spec.get("processing_time_index", -1)),
        "batchable_index": int(spec.get("batchable_index", -1)),
        "batch_max_index": int(spec.get("batch_max_index", -1)),
        "batch_max_scale": float(spec.get("batch_max_scale", 1.0)),
    }
    for key, env in _ENV_KEYS.items():
        os.environ[env] = str(values[key])
    if spec.get("reward_norm") and not os.environ.get("EDRL_REWARD_NORM"):
        os.environ["EDRL_REWARD_NORM"] = str(spec["reward_norm"])

    encoder = sys.modules.get("framework.encoder")
    if encoder is not None:
        have = (encoder.d_s_a, encoder.d_s, encoder.constraint_id, encoder.pt_id, encoder.batchable_id,
                encoder.batch_max_id, float(encoder.batch_max_scale))
        if have != tuple(values.values()):
            raise RuntimeError(
                "framework.encoder was imported before the system spec was applied "
                f"(has {encoder.describe()}; system needs {values})."
            )


def configure(system: str, system_args: list[str] | None = None) -> dict[str, Any]:
    spec = load_system_spec(system, system_args)
    apply_system_spec(spec)
    return spec
