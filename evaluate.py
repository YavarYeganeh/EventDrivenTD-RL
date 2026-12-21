"""
Evaluate dispatching policies on test scenarios of a system and compare them.

    python evaluate.py --system examples.synthetic_fab --system_args "--preset small" \
        --policies fifo spt random sac=./results/online_training/<run>/checkpoints/ckpt_final_1201.pt \
        --scenarios 100 101 102 103 104 --horizon_time 4800

A policy is a rule name (random, fifo, spt) or ``<agent>=<checkpoint>`` (agent: dql, sac, ppo, ppo_q, ppo_q_v, cql_q,
cql_ac, iql). ``<checkpoint>`` alone also works: the agent is read from the checkpoint.
Each (policy, scenario) run starts with the same warm-up rule and random streams, so policies are compared on
common random numbers. Results: per-run JSON files, ``summary.csv`` and ``summary.md`` (mean and 95% CI over
scenarios).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shlex
from datetime import datetime
from multiprocessing import get_context

import numpy as np

AGENT_OF_ALGORITHM = {"iql_twin_q": "iql", "iql_polyak": "iql", "ppo_gae": "ppo", "sac_rr": "sac"}
METRICS = ["throughput_per_1000", "moves_per_1000", "mean_cycle_time", "p90_cycle_time", "mean_wait",
           "constraint_violation_rate", "lost_flows", "final_wip"]
EXTRA_METRICS = ["setups_per_1000", "rework_per_1000", "deteriorations_per_1000"]


def parse_policy(text):
    if "=" in text:
        agent, path = text.split("=", 1)
        return agent, os.path.abspath(path)
    if os.path.isfile(text):
        import torch
        algo = str(torch.load(text, map_location="cpu", weights_only=False).get("algorithm", "dql"))
        return AGENT_OF_ALGORITHM.get(algo, algo), os.path.abspath(text)
    return text, ""


def run_one(job):
    system, system_args, label, agent, path, sc, seed, warmup, horizon, latent_dim, out_dir = job
    from sim.local import make_local_system

    overrides = dict(agent=agent, scenario_id=sc, seed=seed, latent_dim=latent_dim, output_dir="")
    if path:
        overrides.update(load_agent=True, load_path=path)
    s, _ = make_local_system(system, system_args, **overrides)
    s.run_until(warmup)
    s.enable_policy_initialization()
    s.run_until(warmup + horizon)
    res = s.results()
    res["policy"] = label
    with open(os.path.join(out_dir, f"{label.replace('/', '_')}_scenario_{sc}.json"), "w") as f:
        json.dump(res, f, indent=1)
    return res


def ci95(x):
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if x.size < 2:
        return float(x.mean()) if x.size else float("nan"), float("nan")
    from math import sqrt
    t = {2: 12.71, 3: 4.30, 4: 3.18, 5: 2.78, 6: 2.57, 7: 2.45, 8: 2.36, 9: 2.31, 10: 2.26}.get(x.size, 1.96 + 2.5 / x.size)
    return float(x.mean()), float(t * x.std(ddof=1) / sqrt(x.size))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--system", default="examples.synthetic_fab")
    p.add_argument("--system_args", default="")
    p.add_argument("--policies", nargs="+", default=["random", "fifo", "spt"])
    p.add_argument("--scenarios", type=int, nargs="+", default=list(range(100, 105)), help="Test scenarios (keep them disjoint from training scenarios).")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--warmup_time", type=float, default=960)
    p.add_argument("--horizon_time", type=float, default=4800)
    p.add_argument("--latent_dim", type=int, default=1024, help="Hidden width of the checkpoints' networks.")
    p.add_argument("--workers", type=int, default=min(16, os.cpu_count() or 1))
    p.add_argument("--output_dir", default="")
    args = p.parse_args()

    from framework.system_spec import configure
    spec = configure(args.system, shlex.split(args.system_args))

    out_dir = args.output_dir or os.path.join("./results/evaluation", datetime.now().strftime("%Y%m%d_%H%M%S"))
    os.makedirs(out_dir, exist_ok=True)

    jobs, labels = [], []
    for text in args.policies:
        agent, path = parse_policy(text)
        label = agent if not path else f"{agent}:{os.path.basename(os.path.dirname(os.path.dirname(path)))[:40]}/{os.path.basename(path)}"
        if label in labels:  # same truncated run name: keep the policies apart
            label = f"{label}#{len(labels) + 1}"
        labels.append(label)
        for sc in args.scenarios:
            jobs.append((args.system, args.system_args, label, agent, path, sc, args.seed, args.warmup_time,
                         args.horizon_time, args.latent_dim, out_dir))

    results = []
    with get_context("spawn").Pool(processes=max(1, min(args.workers, len(jobs)))) as pool:
        for r in pool.imap_unordered(run_one, jobs):
            results.append(r)
            print(f"{r['policy']:<50s} scenario {r['scenario_id']}: throughput={r['throughput_per_1000']:.2f}/1000 "
                  f"cycle={r['mean_cycle_time']:.1f} violations={r['constraint_violation_rate']:.3f}")

    metrics = METRICS + [k for k in EXTRA_METRICS if all(k in r for r in results)]  # system-specific KPIs
    rows = []
    for label in labels:
        rs = [r for r in results if r["policy"] == label]
        row = {"policy": label, "runs": len(rs)}
        for m in metrics:
            mean, h = ci95([r[m] for r in rs])
            row[m], row[m + "_ci95"] = mean, h
        rows.append(row)

    with open(os.path.join(out_dir, "summary.csv"), "w") as f:
        keys = list(rows[0].keys())
        f.write(",".join(keys) + "\n")
        for row in rows:
            f.write(",".join(str(row[k]) for k in keys) + "\n")

    lines = [f"System: {spec.get('name', args.system)}, scenarios {args.scenarios}, horizon {args.horizon_time} "
             f"after {args.warmup_time} warm-up (mean ± 95% CI over scenarios)", "",
             "| policy | " + " | ".join(metrics) + " |", "|---|" + "---|" * len(metrics)]
    for row in rows:
        cells = []
        for m in metrics:
            mean, h = row[m], row[m + "_ci95"]
            cells.append(f"{mean:.3g}" + ("" if math.isnan(h) else f" ± {h:.2g}"))
        lines.append(f"| {row['policy']} | " + " | ".join(cells) + " |")
    with open(os.path.join(out_dir, "summary.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\nResults in {os.path.abspath(out_dir)}")


if __name__ == "__main__":
    main()
