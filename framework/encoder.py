"""
Encoding contract between a system adapter and the RL core.

Every decision is represented as a candidate matrix ``s_a`` of shape ``(n_candidates, d_s_a)``. Each row is the
concatenation ``[state | action]``:

    state  : ``d_s`` features shared by all candidates (system state seen by the decision point)
    action : ``d_s_a - d_s`` features describing the candidate (job, patient, order, ...) and the requesting resource

The RL core only needs the sizes and, optionally, two feature indices:

    constraint_id : index of a normalized time-window constraint feature (``>= 1`` = deadline reached,
                    ``> 2/3`` = close to the deadline). Used by the optional constraint bias of the agents.
                    ``-1`` disables it.
    pt_id         : index of a processing-time feature, used by the SPT heuristic. ``-1`` disables it.

The values are read from environment variables when this module is first imported, so that the trainer and the
simulation workers (separate processes) agree on them. ``framework.system_spec.apply_system_spec`` sets these
variables from the ``SPEC`` declared by a system adapter; the entry points call it before importing any agent or
algorithm.
"""

from __future__ import annotations

import os
from typing import Any

import torch


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, default))
    except ValueError:
        return default


d_s_a = _env_int("EDRL_STATE_ACTION_DIM", 8)       # total row width
d_s = _env_int("EDRL_STATE_DIM", 4)                # shared state block width
d_a = d_s_a - d_s                                  # action block width

constraint_id = _env_int("EDRL_CONSTRAINT_INDEX", -1)
pt_id = _env_int("EDRL_PROCESSING_TIME_INDEX", -1)

# optional batch features (resources that process several candidates at once)
batchable_id = _env_int("EDRL_BATCHABLE_INDEX", -1)     # 1.0 if the requesting resource is a batch resource
batch_max_id = _env_int("EDRL_BATCH_MAX_INDEX", -1)     # batch capacity / batch_max_scale
batch_max_scale = float(os.environ.get("EDRL_BATCH_MAX_SCALE", 1.0))

if not 0 < d_s < d_s_a:
    raise ValueError(f"Invalid encoding sizes: d_s={d_s}, d_s_a={d_s_a}. Need 0 < d_s < d_s_a.")


def extract_s_1_started(s_a_1_parent: torch.Tensor) -> torch.Tensor:
    """
    Next state for an event that started inside a group window but has not finished yet.

    Such an event has no own next decision, so it is bootstrapped from the state seen at the end of the window
    (the parent's next state): the shared state block of the parent's first candidate row followed by an all-zero
    action block. Returns a ``(1, d_s_a)`` tensor.
    """

    state = s_a_1_parent[0, :d_s].unsqueeze(0)
    action = torch.zeros((1, d_a), dtype=s_a_1_parent.dtype)
    return torch.cat([state, action], dim=-1).view(1, d_s_a)


def describe() -> dict[str, Any]:
    return {"d_s_a": d_s_a, "d_s": d_s, "d_a": d_a, "constraint_id": constraint_id, "pt_id": pt_id,
            "batchable_id": batchable_id, "batch_max_id": batch_max_id, "batch_max_scale": batch_max_scale}
