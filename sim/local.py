"""
Run a system adapter in the current process (no trainer, no shared memory): used by the offline data collection,
the reward-normalization fitting and the tests.

``framework.system_spec.configure(system, system_args)`` must have been called before importing this module's
callers' RL modules; ``make_local_system`` does it if needed.
"""

from __future__ import annotations

import shlex
from typing import Any


def make_local_system(system: str, system_args: str | list[str] = "", **overrides: Any):
    from framework.system_spec import configure

    sys_args = shlex.split(system_args) if isinstance(system_args, str) else list(system_args)
    configure(system, sys_args)

    from sim.loader import load_system
    from sim.worker import build_config_from_args, make_parser

    argv = ["--system", system]
    args, _ = make_parser().parse_known_args(argv)
    for k, v in overrides.items():
        setattr(args, k, v)
    config = build_config_from_args(args)
    return load_system(system, config=config, cli_args=args, unknown_args=sys_args), args
