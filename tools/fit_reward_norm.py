"""
Fit the affine reward normalizations z(x) = a*x + b (zero mean, unit variance) of a system from runs with reference
rules, and write them as JSON (read by framework/reward.py).

    python tools/fit_reward_norm.py --system examples.synthetic_fab --system_args "--preset small"

The default output is ``reward_norm_<preset>.json`` in the system package, which the system declares in its SPEC.
Segment terms are fitted for ``--segment_length`` (use the same value for training).
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def affine(x):
    x = np.asarray(x, dtype=float)
    mu, sd = float(np.mean(x)), float(np.std(x))
    a = 1.0 / sd if sd > 1e-9 else 0.0   # constant term -> no contribution
    return {"a": a, "b": -mu * a, "mean": mu, "std": sd, "n": int(x.size)}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--system", default="examples.synthetic_fab")
    p.add_argument("--system_args", default="")
    p.add_argument("--agents", nargs="+", default=["random", "fifo", "spt"])
    p.add_argument("--scenarios", type=int, nargs="+", default=[900, 901, 902])  # disjoint from training (0-99) and test (100-199) scenarios
    p.add_argument("--warmup_time", type=float, default=960)
    p.add_argument("--horizon_time", type=float, default=4800)
    p.add_argument("--segment_length", type=float, default=480)
    p.add_argument("--out", default="")
    args = p.parse_args()

    os.environ["EDRL_REWARD_NORM"] = "none"  # collect raw (unnormalized) values
    from sim.local import make_local_system
    from framework.system_spec import load_system_spec, system_module_name

    ev = {k: [] for k in ("process_time", "idle_time", "R_theta", "rho_i", "e_i")}
    seg = {k: [] for k in ("R_theta_seg", "rho_i_seg", "e_i_seg")}
    rng = np.random.default_rng(0)

    for agent in args.agents:
        for sc in args.scenarios:
            system, _ = make_local_system(args.system, args.system_args, agent=agent, scenario_id=sc, seed=0)
            system.runtime.config.collect_offline = True
            system.kpi_history = float("inf")  # keep the full indicator history for the segment samples
            system.run_until(args.warmup_time)
            system.enable_policy_initialization()
            system.run_until(args.warmup_time + args.horizon_time)
            for e in system.runtime.offline_experiences:
                ev["process_time"].append(e["process_time"])
                ev["idle_time"].append(e["idle_time"])
                ev["R_theta"].append(e["out_moves"] - e["queue_moves"])
                ev["rho_i"].append(e["out_wl"] - e["queue_wl"])
                ev["e_i"].append(e["out_end"] - e["queue_end"])
            kpi = system.kpi
            for t in rng.uniform(args.warmup_time, args.warmup_time + args.horizon_time - args.segment_length, size=400):
                a, b = kpi.indicators_at(t), kpi.indicators_at(t + args.segment_length)
                seg["R_theta_seg"].append(b["moves"] - a["moves"])
                seg["rho_i_seg"].append(b["wl"] - a["wl"])
                seg["e_i_seg"].append(b["end"] - a["end"])
            print(f"{agent:>6s} scenario {sc}: {len(system.runtime.offline_experiences)} experiences")

    out = {k: affine(v) for k, v in {**ev, **seg}.items()}
    out["_meta"] = {"system": args.system, "system_args": args.system_args, "segment_length": args.segment_length,
                    "agents": args.agents, "scenarios": args.scenarios}

    path = args.out
    if not path:
        mod = __import__(system_module_name(args.system), fromlist=["_"])
        preset = shlex.split(args.system_args)
        preset = preset[preset.index("--preset") + 1] if "--preset" in preset else "medium"
        path = os.path.join(os.path.dirname(mod.__file__), f"reward_norm_{preset}.json")
    with open(path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"written {path}")
    for k, v in out.items():
        if not k.startswith("_"):
            print(f"  {k:12s} mean={v['mean']:.3f} std={v['std']:.3f}")


if __name__ == "__main__":
    main()
