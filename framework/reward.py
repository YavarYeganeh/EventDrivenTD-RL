"""
Event-level and system-level rewards.

Event reward (computed by the simulation worker for every decision):
    r_event = alpha * z(-process_time) + beta * z(-idle_time) + zeta * constraint_penalty

System reward over a time span [queue_time, out_time] (an event span, or a sampled segment of length h):
    r_system = gamma * z(Δ completed operations) + delta * z(Δ workload) + phi * z(Δ completed flows)

z(.) are affine normalizations x -> a*x + b fitted on runs of the system with a reference policy
(``tools/fit_reward_norm.py``) and stored as JSON next to the system adapter. Without a file the identity is used.

``extract`` / ``extract_started`` build the experience dictionaries written to the replay buffer from a generic
KPI provider (see ``sim/dispatch.py``), so this module contains no system-specific logic.
"""

import json
import math
import os

import torch

from framework.encoder import constraint_id


""" Constraint penalty """

PUSH_THRESHOLD = 2 / 3   # normalized constraint feature: close to the deadline
BLOCK_THRESHOLD = 1.0    # normalized constraint feature: deadline reached

SLOPE1_CONSTRAINT = 0.5 / PUSH_THRESHOLD
SLOPE2_CONSTRAINT = 0.5 / (BLOCK_THRESHOLD - PUSH_THRESHOLD)


def constraint_penalty(t):
    """
    efficient scalar (float) version of the time-window constraint penalty.
    t is the normalized constraint feature (elapsed / allowed).
    piecewise linear penalty:
      - [0, push_threshold] → linear to 0.5
      - (push_threshold, block_threshold] → linear to 1.0
      - > block_threshold → 1.0
    returns negative penalty value.
    """
    if t <= PUSH_THRESHOLD:
        penalty = SLOPE1_CONSTRAINT * max(t, 0.0)
    elif t <= BLOCK_THRESHOLD:
        penalty = 0.5 + SLOPE2_CONSTRAINT * (t - PUSH_THRESHOLD)
    else:
        penalty = 1.0

    return -penalty  # it's negative as per penalty


""" Normalization """

NORM_KEYS = ("process_time", "idle_time", "R_theta", "rho_i", "e_i", "R_theta_seg", "rho_i_seg", "e_i_seg")

_NORM_PATH = None  # set by set_norm_path (entry points) or EDRL_REWARD_NORM


def set_norm_path(path):
    global _NORM_PATH
    _NORM_PATH = path
    if path:
        os.environ["EDRL_REWARD_NORM"] = path


def _load_norm_params(path=None):

    """Load normalization params ({key: {'a': .., 'b': ..}}) and build x->ax+b funcs (event terms are negated)."""

    path = path or _NORM_PATH or os.environ.get("EDRL_REWARD_NORM", "")
    params = {}
    if path == "none":  # explicit request for raw (unnormalized) values
        path = ""
    elif path:
        try:
            with open(path, "r") as f:
                params = json.load(f)
        except Exception as e:
            print(f"[Reward] WARNING: could not load reward normalization at {path}: {e}. Using identity.")
    if not path and not params and os.environ.get("EDRL_REWARD_NORM") != "none":
        print("[Reward] WARNING: no reward normalization file given. Using identity.")

    def _ab(key):
        p = params.get(key, {"a": 1.0, "b": 0.0})
        return float(p["a"]), float(p["b"])

    tr = {}
    for key in NORM_KEYS:
        a, b = _ab(key)
        if key in ("process_time", "idle_time"):
            # always positive -> smaller is better -> negative transformation
            tr[key] = (lambda x, a=a, b=b: - (a * x + b))
        else:
            tr[key] = (lambda x, a=a, b=b: a * x + b)
    return tr


class Aggregator:

    def __init__(self, alpha=1, beta=1, zeta=1, gamma=1, delta=1, phi=1, constraint_term=True, dtype=torch.float32, norm_path=None):
        self.alpha = alpha
        self.beta  = beta
        self.gamma = gamma
        self.delta = delta
        self.phi   = phi
        self.dtype = dtype
        self.zeta  = zeta if (constraint_term and constraint_id >= 0) else 0.0

        # load normalization transforms once
        self._tr = _load_norm_params(norm_path)

    def __call__(self, experience, only_event=False, for_offline=False, skip_system=False):
        return self.aggregate(
            experience,
            alpha=self.alpha,
            beta=self.beta,
            zeta=self.zeta,
            gamma=self.gamma,
            delta=self.delta,
            phi=self.phi,
            dtype=self.dtype,
            tr=self._tr,
            only_event=only_event,
            for_offline=for_offline,
            skip_system=skip_system,
        )

    @staticmethod
    def aggregate(experience, alpha=1, beta=1, zeta=1, gamma=1, delta=1, phi=1, dtype=torch.float32, tr=None, only_event=False, for_offline=False, skip_system=False):

        if tr is None:
            tr = _load_norm_params()

        # -------- Event-based (normalize first) --------
        p_t_raw = float(experience["process_time"])
        t_id_raw = float(experience["idle_time"])

        p_t_z  = tr["process_time"](p_t_raw)
        t_id_z = tr["idle_time"](t_id_raw)

        pros_term = alpha * p_t_z
        idle_term = beta  * t_id_z

        # time-window constraint penalty of the selected candidate(s)
        # (offline records store paths, not tensors: as in the original, no constraint term offline)
        if zeta and constraint_id >= 0 and not for_offline:
            s_a_0 = experience["s_a_0"]
            if not isinstance(s_a_0, torch.Tensor):
                s_a_0 = torch.as_tensor(s_a_0)
            t_constraint = float(s_a_0.reshape(-1, s_a_0.shape[-1])[:, constraint_id].max().item())
            constraint_term = zeta * constraint_penalty(t_constraint)
        else:
            constraint_term = 0.0

        r_event = pros_term + idle_term + constraint_term

        if for_offline or only_event or skip_system:
            r_elements = [pros_term, idle_term, constraint_term, 0.0, 0.0, 0.0]  # placeholders for system-level terms
            if skip_system:
                return torch.tensor(r_event, dtype=dtype), torch.tensor(0.0, dtype=dtype), torch.tensor(r_elements, dtype=dtype).view(1, -1)
            return torch.tensor(r_event, dtype=dtype), torch.tensor(r_elements, dtype=dtype).view(1, -1)

        # -------- System-level (normalize first) --------
        R_theta_raw = float(experience["out_moves"]) - float(experience["queue_moves"])
        rho_i_raw   = float(experience["out_wl"])    - float(experience["queue_wl"])
        e_i_raw     = float(experience["out_end"])   - float(experience["queue_end"])

        R_theta_z = tr["R_theta"](R_theta_raw)
        rho_i_z   = tr["rho_i"](rho_i_raw)
        e_i_z     = tr["e_i"](e_i_raw)

        r_system = gamma * R_theta_z + delta * rho_i_z + phi * e_i_z

        # elements (all normalized contributions)
        r_elements = [
            pros_term,                 # alpha * p_t_z
            idle_term,                 # beta  * t_id_z
            constraint_term,           # zeta  * constraint_penalty
            gamma * R_theta_z,
            delta * rho_i_z,
            phi * e_i_z,
        ]

        return (
            torch.tensor(r_event, dtype=dtype),
            torch.tensor(r_system, dtype=dtype),
            torch.tensor(r_elements, dtype=dtype).view(1, -1),
        )


class Segment_Aggregator:

    def __init__(self, gamma=1, delta=1, phi=1, dtype=torch.float32, norm_path=None):

        self.gamma = gamma
        self.delta = delta
        self.phi   = phi
        self.dtype = dtype

        # load normalization transforms once
        self._tr = _load_norm_params(norm_path)

    def __call__(self, rb, seg_start_pos, seg_end_pos,):
        return self.aggregate(
            rb, seg_start_pos, seg_end_pos,
            gamma=self.gamma,
            delta=self.delta,
            phi=self.phi,
            dtype=self.dtype,
            tr=self._tr,
        )

    @staticmethod
    def aggregate(rb, seg_start_pos, seg_end_pos, gamma=1, delta=1, phi=1, dtype=torch.float32, tr=None,):

        if tr is None:
            tr = _load_norm_params()

        start = rb[seg_start_pos]
        end = rb[seg_end_pos]

        # -------- System-level (normalize first) --------
        R_theta_raw = float(end["out_moves"]) - float(start["queue_moves"])
        rho_i_raw   = float(end["out_wl"])    - float(start["queue_wl"])
        e_i_raw     = float(end["out_end"])   - float(start["queue_end"])

        R_theta_z = tr["R_theta_seg"](R_theta_raw)
        rho_i_z   = tr["rho_i_seg"](rho_i_raw)
        e_i_z     = tr["e_i_seg"](e_i_raw)

        r_system = gamma * R_theta_z + delta * rho_i_z + phi * e_i_z

        # elements (all normalized contributions)
        r_elements = [
            gamma * R_theta_z,
            delta * rho_i_z,
            phi * e_i_z,
        ]

        return (
            torch.tensor(r_system, dtype=dtype),
            torch.tensor(r_elements, dtype=dtype).view(1, -1),
        )


""" Experience extraction """


def extract(kpi, entity_name, time, aggregate_func, s_a_0, s_a_0_probs, s_a_0_all, s_a_1, skip_system=False):

    """
    Completed experience of ``entity_name`` (called at its next decision, ``time``).

    ``kpi`` is a KPI provider (``sim.dispatch.KPITracker``) that recorded queue/in/out/idle times of the event and
    exposes the system indicators at any past time. Returns None if the event times are not consistent.
    """

    ev = kpi.event_times(entity_name)

    data = {}
    data["queue_time"] = float(ev["queue_time"])
    data["in_time"]    = float(ev["in_time"])
    data["out_time"]   = float(ev["out_time"])

    # times are set after the previous reset
    if not (0 <= data["queue_time"] <= data["in_time"] <= data["out_time"]):
        print(
            f"[Reward-Extract] Warning: Skipping extract as invalid times setting for '{entity_name}': "
            f"queue_time={data['queue_time']}, in_time={data['in_time']}, out_time={data['out_time']}"
        )
        kpi.reset_event(entity_name)
        return None

    data["call_time"] = float(time)
    data["entity_name"] = entity_name

    data["idle_time"]  = float(ev["idle_time"])
    data["process_time"] = data["out_time"] - data["in_time"]

    # system indicators at the start (queue) and end (out) of the event
    for side in ("queue", "out"):
        ind = kpi.indicators_at(data[f"{side}_time"])
        data[f"{side}_sat"] = ind["sat"]
        data[f"{side}_wl"] = ind["wl"]
        data[f"{side}_moves"] = ind["moves"]
        data[f"{side}_end"] = ind["end"]

    data["s_a_0"] = s_a_0
    data["log_prob"] = torch.log(s_a_0_probs + 1e-12).sum()  # sum for the case batch/multi select actions
    data["s_a_0_all"] = s_a_0_all
    data["s_a_1"] = s_a_1  # all candidates

    data["r_event"], data["r_system"], data["r_elements"] = aggregate_func(data, skip_system=skip_system)

    # finally resetting time kpis upon extraction
    kpi.reset_event(entity_name)

    return data


def extract_started(entity_name, time, aggregate_func, s_a_0, probs, s_a_0_all, idle_time, process_time):

    started_experience = {
        "entity_name": entity_name,
        "s_a_0": s_a_0,
        "log_prob": torch.log(probs + 1e-12).sum(),  # sum for the case batch/multi select actions
        "s_a_0_all": s_a_0_all,
        "call_time": time,
        "queue_time": time,
        "idle_time": idle_time,
        "process_time": process_time,
    }

    # system elements in r_elements are placeholders and are completed at extract
    started_experience["r_event"], started_experience["r_elements"] = aggregate_func(started_experience, only_event=True)

    return started_experience


def is_finite(x):
    return x is not None and math.isfinite(float(x))
