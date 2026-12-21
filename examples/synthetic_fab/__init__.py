"""
Synthetic fab example system.

    --system examples.synthetic_fab --system_args "--preset medium --structure_seed 0"

Importing this package is light (no torch / RL imports), so the entry points can read the encoding sizes
(``get_spec``) before the RL core is imported.
"""

from __future__ import annotations

import argparse
import os

_HERE = os.path.dirname(os.path.abspath(__file__))


def _parse(system_args):
    p = argparse.ArgumentParser(prog="synthetic_fab", add_help=False)
    p.add_argument("--preset", default="medium", choices=["small", "medium", "large"])
    p.add_argument("--structure_seed", type=int, default=0)
    p.add_argument("--load", type=float, default=None, help="Fixed load factor (default: drawn per scenario).")
    args, _ = p.parse_known_args(list(system_args or []))
    return args


def get_spec(system_args=None) -> dict:
    from examples.synthetic_fab.structure import dims  # numpy only

    a = _parse(system_args)
    d = dims(a.preset)
    G, P, d_s = d["G"], d["P"], d["d_s"]
    norm = os.path.join(_HERE, f"reward_norm_{a.preset}.json")
    return dict(
        name=f"synthetic_fab[{a.preset}]",
        state_dim=d_s,
        state_action_dim=d_s + d["d_a"],
        processing_time_index=d_s + P + 1,
        constraint_index=d_s + P + 3,
        batchable_index=d_s + P + 9 + G,
        batch_max_index=d_s + P + 9 + G + 1,
        batch_max_scale=8.0,
        reward_norm=norm if os.path.isfile(norm) else "",
    )


def build_system(config=None, cli_args=None, unknown_args=None):
    from examples.common.shop import build_shop_system
    from examples.synthetic_fab.system import SyntheticFab

    a = _parse(unknown_args)
    params = dict(preset=a.preset, structure_seed=a.structure_seed)
    if a.load is not None:
        params["load"] = a.load
    return build_shop_system(SyntheticFab, params, config, cli_args)
