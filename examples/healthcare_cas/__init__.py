"""
Synthetic healthcare complex adaptive system example.

    --system examples.healthcare_cas --system_args "--preset medium --structure_seed 0"

Importing this package is light (no torch / RL imports), so the entry points can read the encoding sizes
(``get_spec``) before the RL core is imported.
"""

from __future__ import annotations

import argparse
import os

_HERE = os.path.dirname(os.path.abspath(__file__))


def _parse(system_args):
    p = argparse.ArgumentParser(prog="healthcare_cas", add_help=False)
    p.add_argument("--preset", default="medium", choices=["small", "medium", "large"])
    p.add_argument("--structure_seed", type=int, default=0)
    p.add_argument("--demand", type=float, default=None, help="Fixed demand multiplier (default: drawn per scenario).")
    args, _ = p.parse_known_args(list(system_args or []))
    return args


def get_spec(system_args=None) -> dict:
    from examples.healthcare_cas.structure import N_ACUITY, dims  # numpy only

    a = _parse(system_args)
    d = dims(a.preset)
    G, P, d_s = d["G"], d["P"], d["d_s"]
    base = d_s + N_ACUITY + P
    norm = os.path.join(_HERE, f"reward_norm_{a.preset}.json")
    return dict(
        name=f"healthcare_cas[{a.preset}]",
        state_dim=d_s,
        state_action_dim=d_s + d["d_a"],
        processing_time_index=base + 1,
        constraint_index=base + 2,
        batchable_index=base + 9 + G,
        batch_max_index=base + 9 + G + 1,
        batch_max_scale=8.0,
        reward_norm=norm if os.path.isfile(norm) else "",
    )


def build_system(config=None, cli_args=None, unknown_args=None):
    from examples.common.shop import build_shop_system
    from examples.healthcare_cas.system import HealthcareCAS

    a = _parse(unknown_args)
    params = dict(preset=a.preset, structure_seed=a.structure_seed)
    if a.demand is not None:
        params["demand"] = a.demand
    return build_shop_system(HealthcareCAS, params, config, cli_args)
