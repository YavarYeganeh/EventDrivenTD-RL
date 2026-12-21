"""
Collect an offline dataset by running a system with behavior policies (rules or a trained checkpoint).

    python collect_offline.py --system examples.synthetic_fab --system_args "--preset small" \
        --scenarios 0 1 2 3 4 5 --agents random fifo spt --horizon_time 9600 --data_path ./data/offline/fab_small

Layout of the dataset:
    <data_path>/scenario_<id>/*.bin     state-action matrices (float32, rows of d_s_a)
    <data_path>/metadata.pkl.gz         {scenario_id: {exp_id: experience record with file paths and "nested" ids}}
    <data_path>/dataset.json            system, spec and collection settings

"nested" lists the experiences that start inside the span [queue_time, out_time) of an experience (the group of
events used by event-level TD aggregation offline).
"""

from __future__ import annotations

import argparse
import bisect
import gzip
import json
import os
import pickle
import shlex
from multiprocessing import get_context


def collect_scenario(job):
    (system, system_args, sc, agent, load_path, warmup, horizon, out_dir, seed, latent_dim) = job

    from sim.local import make_local_system

    overrides = dict(agent=agent, scenario_id=sc, seed=seed, latent_dim=latent_dim)
    if load_path:
        overrides.update(load_agent=True, load_path=load_path)
    s, _ = make_local_system(system, system_args, **overrides)
    s.runtime.config.collect_offline = True
    s.run_until(warmup)
    s.enable_policy_initialization()
    s.run_until(warmup + horizon)

    os.makedirs(out_dir, exist_ok=True)
    records = {}
    for k, e in enumerate(s.runtime.offline_experiences):
        paths = {}
        for key in ("s_a_0", "s_a_1", "s_a_0_all"):
            arr = e[key].detach().cpu().float().numpy()
            path = os.path.join(out_dir, f"{k}_{key}.bin")
            arr.tofile(path)
            paths[key] = os.path.abspath(path)
        rec = {key: (float(e[key]) if not isinstance(e[key], (str, bytes)) else e[key]) for key in (
            "call_time", "queue_time", "in_time", "out_time", "idle_time", "process_time",
            "out_sat", "queue_sat", "out_wl", "queue_wl", "out_moves", "out_end", "queue_moves", "queue_end")}
        rec.update(paths)
        rec.update(entity_name=e["entity_name"], dtype="float32", log_prob=float(e["log_prob"]), exp_id=k, agent=agent)
        records[k] = rec
    add_nested(records)
    return sc, records


def add_nested(records, action_based=True):
    """Nested experiences per record (same rule as the online samplers' groups)."""
    exp_list = sorted((r["queue_time"], r["out_time"], k) for k, r in records.items())
    queue_times = [q for q, _, _ in exp_list]
    for q_i, o_i, k in exp_list:
        left = bisect.bisect_left(queue_times, q_i)
        right = bisect.bisect_right(queue_times, o_i)
        nested = []
        for j in range(left, right):
            q_j, o_j, k_j = exp_list[j]
            if k_j == k:
                continue
            if (action_based and q_j < o_i) or (not action_based and q_i <= o_j <= o_i):
                nested.append(k_j)
        records[k]["nested"] = nested


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--system", default="examples.synthetic_fab")
    p.add_argument("--system_args", default="")
    p.add_argument("--scenarios", type=int, nargs="+", default=list(range(8)))
    p.add_argument("--agents", nargs="+", default=["random", "fifo", "spt"], help="Behavior policies, cycled over scenarios.")
    p.add_argument("--load_path", default="", help="Checkpoint for RL behavior agents (e.g. --agents sac).")
    p.add_argument("--latent_dim", type=int, default=1024)
    p.add_argument("--warmup_time", type=float, default=960)
    p.add_argument("--horizon_time", type=float, default=9600)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    p.add_argument("--data_path", default="./data/offline/default")
    args = p.parse_args()

    from framework.system_spec import configure
    spec = configure(args.system, shlex.split(args.system_args))

    jobs = []
    for n, sc in enumerate(args.scenarios):
        agent = args.agents[n % len(args.agents)]
        jobs.append((args.system, args.system_args, sc, agent, args.load_path, args.warmup_time, args.horizon_time,
                     os.path.join(args.data_path, f"scenario_{sc}"), args.seed, args.latent_dim))

    os.makedirs(args.data_path, exist_ok=True)
    meta = {}
    with get_context("spawn").Pool(processes=max(1, min(args.workers, len(jobs)))) as pool:
        for sc, records in pool.imap_unordered(collect_scenario, jobs):
            meta[sc] = records
            print(f"scenario {sc}: {len(records)} experiences")

    with gzip.open(os.path.join(args.data_path, "metadata.pkl.gz"), "wb") as f:
        pickle.dump(meta, f)
    with open(os.path.join(args.data_path, "dataset.json"), "w") as f:
        json.dump({"system": args.system, "system_args": args.system_args, "spec": spec, **vars(args)}, f, indent=1)
    print(f"Dataset written to {os.path.abspath(args.data_path)} ({sum(len(m) for m in meta.values())} experiences)")


if __name__ == "__main__":
    main()
