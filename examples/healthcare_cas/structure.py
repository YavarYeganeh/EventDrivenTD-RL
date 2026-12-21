"""
Seeded generator of a synthetic hospital emergency/acute-care network, used as a complex adaptive system (CAS).

Resource groups (staff or equipment pools) and patient pathways are synthetic. The network is a CAS because its
agents adapt to each other and to the system state:

    * patients deteriorate while waiting (acuity can worsen; treatment then takes longer)
    * patients with low acuity may abandon the queue when their patience runs out
    * demand adapts to the system's reputation (recent waiting times relative to targets)
    * staff fatigue builds up with continuous work and slows service; it recovers when idle
    * imaging rooms switch between modalities with a changeover time, so the order of exams changes their capacity
    * patients discharged after long waits are more likely to return later (re-visits)

These feedback loops make the long-run outcome of a dispatching rule hard to predict from local decisions.
"""

from __future__ import annotations

import numpy as np

# Generic resource roles: (name, base service time [min], batch capacity, setup between families [min], families)
ROLES = [
    ("TRIAGE",     6.0,  1, 0.0, 1),
    ("PHYSICIAN", 18.0,  1, 0.0, 1),
    ("IMAGING",   20.0,  1, 25.0, 3),  # three modalities: switching (room / protocol changeover) costs a setup
    ("LAB",       35.0,  6, 0.0, 1),   # analyzer: samples processed in batches
    ("TREATMENT", 40.0,  1, 0.0, 1),
    ("SPECIALIST", 30.0, 1, 0.0, 1),
    ("DISCHARGE", 12.0,  1, 0.0, 1),
]

PRESETS = {
    #           role multiplicity    pathways   staff per role       arrivals per day
    "small":  dict(role_copies=1, n_pathways=4,  staff=(2, 3), arrivals_per_day=120),
    "medium": dict(role_copies=1, n_pathways=8,  staff=(3, 5), arrivals_per_day=220),
    "large":  dict(role_copies=2, n_pathways=14, staff=(4, 7), arrivals_per_day=450),
}

N_ACUITY = 5                     # 1 = most urgent ... 5 = least urgent
TARGET_WAIT = [5.0, 15.0, 30.0, 60.0, 120.0]   # target waiting time per acuity level [min]
ACUITY_MIX = [0.03, 0.17, 0.45, 0.25, 0.10]
N_FAMILIES = 3
SETUP_SHARE = 0.3   # share of imaging exams with a changeover assumed when sizing (changeover-aware scheduling)


def generate(preset: str = "medium", structure_seed: int = 0) -> dict:
    p = PRESETS[preset]
    rng = np.random.default_rng([structure_seed, 31337])

    groups = []
    role_of = []
    for copy in range(p["role_copies"]):
        for r, (name, ptime, cap, setup, fams) in enumerate(ROLES):
            if copy > 0 and name in ("TRIAGE", "DISCHARGE"):
                continue  # one shared front door and exit
            groups.append(dict(index=len(groups), role=r, name=name if copy == 0 else f"{name}{copy}",
                               n_resources=int(rng.integers(p["staff"][0], p["staff"][1] + 1)),
                               batch_cap=cap, setup_time=setup, base_ptime=ptime * float(rng.uniform(0.85, 1.15)),
                               n_families=fams, mtbf=0.0, mttr=0.0))
            role_of.append(r)

    by_role = {}
    for g in groups:
        by_role.setdefault(g["role"], []).append(g["index"])

    def pick(role):
        return int(rng.choice(by_role[role]))

    pathways = []
    for k in range(p["n_pathways"]):
        seq = [pick(0), pick(1)]                       # triage, first physician assessment
        n_mid = int(rng.integers(1, 5))
        for _ in range(n_mid):
            seq.append(pick(int(rng.choice([2, 3, 4, 5], p=[0.3, 0.35, 0.2, 0.15]))))
            if rng.random() < 0.5:
                seq.append(pick(1))                    # re-assessment (re-entrant visits)
        seq.append(pick(6))                            # discharge / transfer
        steps = []
        for gi in seq:
            g = groups[gi]
            steps.append(dict(group=gi, ptime=g["base_ptime"] * float(rng.lognormal(0, 0.2)),
                              family=int(rng.integers(g["n_families"])), window=1.0))  # window set by acuity
        pathways.append(dict(index=k, steps=steps, weight=float(rng.uniform(0.5, 1.5)), priority=0.0))

    # size the staff pools for the nominal demand (moderately high utilization)
    rate = p["arrivals_per_day"] / 1440.0
    w = np.array([pw["weight"] for pw in pathways]); w = w / w.sum()
    load = np.zeros(len(groups))
    for pw, wt in zip(pathways, w):
        for st in pw["steps"]:
            g = groups[st["group"]]
            load[st["group"]] += wt * (st["ptime"] / (0.4 * g["batch_cap"] if g["batch_cap"] > 1 else 1.0) + SETUP_SHARE * g["setup_time"])
    for g in groups:
        if g["setup_time"] > 0:   # imaging: scarce equipment, sized tightly (its capacity depends on the exam order)
            need = rate * 1.1 * load[g["index"]] / float(rng.uniform(0.85, 0.92))
        else:                     # staff pools: margin for the daily peak, deterioration and fatigue
            need = rate * 1.35 * load[g["index"]] / float(rng.uniform(0.75, 0.88))
        g["n_resources"] = max(int(np.ceil(need)), 1)

    return dict(preset=preset, structure_seed=structure_seed, groups=groups, pathways=pathways,
                arrivals_per_day=p["arrivals_per_day"])


def dims(preset: str) -> dict:
    p = PRESETS[preset]
    G = len(ROLES) * p["role_copies"] - 2 * (p["role_copies"] - 1)
    P = p["n_pathways"]
    d_s = 3 * G + N_ACUITY + 5
    d_a = N_ACUITY + P + 9 + G + 2 + N_FAMILIES + 1
    return dict(G=G, P=P, d_s=d_s, d_a=d_a)
