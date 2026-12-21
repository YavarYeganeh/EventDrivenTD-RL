"""
Seeded generator of a synthetic semiconductor-like fab (a re-entrant flow line). Everything is synthetic: the number
of tool groups, flow types, routes and times are drawn from simple distributions.

Characteristics reproduced at a generic level:
    * re-entrant routes: each flow type cycles through "layers" that revisit a common set of tool groups
    * a few batch tool groups (several flows processed together, long processing times)
    * setup families on about half of the single-wafer tool groups; a family change costs a setup comparable to the
      processing time, so the order in which a tool takes its work changes its effective capacity
    * random tool failures
    * time-window constraints: maximum waiting time between some consecutive steps; a flow that starts the step
      after its window needs rework (longer processing)

Tool groups are sized for a setup-aware schedule (see SETUP_SHARE): a dispatching policy that ignores setups loses
capacity on the setup groups, so there is room for a learned policy to improve on first-come-first-served.
"""

from __future__ import annotations

import numpy as np

PRESETS = {
    #            groups  flow types  layers   steps/layer  tools per group  batch groups
    "small":  dict(n_groups=8,  n_types=3,  layers=(3, 4),   steps_per_layer=(4, 6), tools=(2, 3),  n_batch=1, starts_per_day=40),
    "medium": dict(n_groups=16, n_types=6,  layers=(5, 7),   steps_per_layer=(5, 8), tools=(2, 5),  n_batch=2, starts_per_day=60),
    "large":  dict(n_groups=30, n_types=12, layers=(8, 12),  steps_per_layer=(6, 9), tools=(3, 8),  n_batch=4, starts_per_day=90),
}

N_FAMILIES = 4      # maximum setup / batch families per tool group
SETUP_SHARE = 0.4   # share of operations with a setup assumed when sizing the tool groups (setup-aware schedule)
REWORK = 1.0        # extra processing (fraction of the step time) after a time-window violation


def generate(preset: str = "medium", structure_seed: int = 0) -> dict:
    """Return a plain-dict description of the fab (groups and flow types)."""

    p = PRESETS[preset]
    rng = np.random.default_rng([structure_seed, 2024])
    G, P = p["n_groups"], p["n_types"]

    groups = []
    batch_groups = set(rng.choice(G, size=p["n_batch"], replace=False).tolist())
    for g in range(G):
        is_batch = g in batch_groups
        has_setup = (not is_batch) and rng.random() < 0.5
        base_ptime = float(rng.uniform(180, 300)) if is_batch else float(rng.lognormal(np.log(25), 0.5))
        groups.append(dict(
            index=g,
            n_resources=int(rng.integers(p["tools"][0], p["tools"][1] + 1)) + (1 if is_batch else 0),
            batch_cap=int(rng.integers(4, 9)) if is_batch else 1,
            setup_time=base_ptime * float(rng.uniform(1.0, 2.0)) if has_setup else 0.0,
            mtbf=float(rng.uniform(1500, 4000)),
            mttr=float(rng.uniform(30, 150)),
            base_ptime=base_ptime,
            n_families=(int(rng.integers(3, N_FAMILIES + 1)) if has_setup else int(rng.integers(2, N_FAMILIES + 1))) if (has_setup or is_batch) else 1,
        ))

    # a layer template: ordered visits of tool groups shared by all flow types
    templates = []
    for _ in range(3):
        k = int(rng.integers(p["steps_per_layer"][0], p["steps_per_layer"][1] + 1))
        seq = rng.choice(G, size=k, replace=True).tolist()
        templates.append(seq)

    flow_types = []
    for t in range(P):
        n_layers = int(rng.integers(p["layers"][0], p["layers"][1] + 1))
        speed = float(rng.lognormal(0.0, 0.15))  # flow-type-specific time factor
        steps = []
        for layer in range(n_layers):
            seq = list(templates[int(rng.integers(len(templates)))])
            if rng.random() < 0.3:  # small variations between flow types
                seq[int(rng.integers(len(seq)))] = int(rng.integers(G))
            for g in seq:
                grp = groups[g]
                family = int(rng.integers(grp["n_families"]))
                ptime = grp["base_ptime"] * (speed if grp["batch_cap"] == 1 else 1.0) * float(rng.lognormal(0, 0.1))
                window = 0.0
                if steps and groups[steps[-1]["group"]]["batch_cap"] > 1 or (steps and rng.random() < 0.08):
                    window = float(rng.uniform(60, 180))  # max waiting time after the previous step
                steps.append(dict(group=int(g), ptime=float(ptime), family=family, window=window))
        flow_types.append(dict(index=t, steps=steps, weight=float(rng.uniform(0.5, 1.5)),
                               priority=float(rng.random() < 0.2)))

    # size the tool groups for the nominal start rate: every group gets a target utilization (a few bottlenecks)
    rate = p["starts_per_day"] / 1440.0
    w = np.array([ft["weight"] for ft in flow_types]); w = w / w.sum()
    load = np.zeros(G)
    for ft, wt in zip(flow_types, w):
        for st in ft["steps"]:
            grp = groups[st["group"]]
            per_flow = st["ptime"] / (0.75 * grp["batch_cap"] if grp["batch_cap"] > 1 else 1.0)
            load[st["group"]] += wt * (per_flow + SETUP_SHARE * grp["setup_time"])
    for grp in groups:
        avail = grp["mtbf"] / (grp["mtbf"] + grp["mttr"])
        target_util = float(rng.uniform(0.70, 0.88)) if rng.random() < 0.8 else float(rng.uniform(0.90, 0.95))
        need = rate * load[grp["index"]] / (avail * target_util)
        grp["n_resources"] = max(int(np.ceil(need)), p["tools"][0]) if load[grp["index"]] > 0 else 1

    return dict(preset=preset, structure_seed=structure_seed, groups=groups, flow_types=flow_types)


def dims(preset: str) -> dict:
    """Encoding sizes of a preset (see encoder layout in system.py)."""

    G, P = PRESETS[preset]["n_groups"], PRESETS[preset]["n_types"]
    d_s = 3 * G + P + 8
    d_a = P + 9 + G + 2 + N_FAMILIES
    return dict(G=G, P=P, d_s=d_s, d_a=d_a)
