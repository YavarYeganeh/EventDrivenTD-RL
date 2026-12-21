"""Duration-weighted event aggregation (paper Eq. 13) for the online algorithms (DQL, SAC, PPO, PPO-Q, PPO-QV).

framework/sampler.py is NOT modified. `latest_experiences_full` reuses its helpers (find_last_valid, nested_experiences,
started_experiences, extract_s_1_started) and preserves `sampler.latest_experiences` grouping, order, duration weights
and next states for ordinary parent selection. Parent indices are canonicalized after circular-buffer wraparound;
an unmet threshold is relaxed after at most one small-buffer scan. It additionally loads each event's candidate set and stored
behavior log-prob (needed by SAC and PPO) and returns the online batch format used by the event-segment path, plus the
aggregation weights.

Group of a parent event e0 (one per scenario): events contained in e0's span (incl. e0) and events started in the span
but unfinished (their next state is the parent's edge state). Weight of an event = its duration inside the span,
normalized to sum to 1 within the group. Group reward r_g(e0) = the parent's r_system.

Loss per group (Eq. 13):  ( sum_e w_e * delta_e  -  r_g(e0) )^2,  delta_e = Q(s_e, a_e) - r_e - gamma * V(s'_e).
"""
import numpy as np
import torch

from framework.encoder import d_s_a
from framework.sampler import find_last_valid, nested_experiences, started_experiences, extract_s_1_started


def group_mean(x, sl, w=None):
    """Group aggregation of per-event values x over slice sl.
    w is None -> plain mean (Eq. 12, unchanged behavior).
    w given   -> duration-weighted mean sum(w*x)/sum(w) (Eq. 13); weights are normalized per group by the sampler,
                 the division keeps the result exact if a caller passes unnormalized weights."""
    if w is None:
        return x[sl].mean()
    xs = x[sl].reshape(-1)
    ws = w[sl].reshape(-1).to(dtype=xs.dtype, device=xs.device)
    return (ws * xs).sum() / ws.sum()


def latest_experiences_full(rb, cmd, gamma, s_a_dim=d_s_a, scenario_list=None, num_sampled_scenarios=None,
                            threshold=None, with_candidate_info=True):
    """Original latest groups/weights, with safe parent selection, in the online format:
    (s_a_0, log_prob_0, s_a_0_all, s_a_1, r_event, r_group, reward_elements, group_sizes, s0_sizes, s0_all_sizes,
     s1_sizes, gammas, agg_weights). log_prob_0, s_a_0_all and s0_all_sizes are None if with_candidate_info is False."""
    import random
    group_sizes, s0_sizes, s1_sizes, s0_all_sizes = [], [], [], []
    if not scenario_list:
        scenario_list = random.sample(list(rb.keys()), num_sampled_scenarios)
    s0_list, s1_list, s0_all_list, logp_list = [], [], [], []
    r_event_list, r_group_list, r_elements_list, weights_list = [], [], [], []

    for seed in scenario_list:
        records = rb[seed]
        if not np.any(records["active"] & records["Completed"]):
            raise ValueError(f"Scenario {seed} has no active, completed parent event")
        # Relax an unmet threshold before a small buffer is scanned past its
        # bounds. Canonical indices also prevent counting a wrapped parent twice.
        position = find_last_valid(seed, cmd, rb, threshold,
                                   max_steps=min(10000, len(records))) % len(records)
        r_system = rb[seed][position]["r_system"]
        r_elements_system = torch.as_tensor(rb[seed][position]["r_elements"][-3:], dtype=torch.float32).view(1, -1)
        s_a_1_parent = np.fromfile(rb[seed][position]["s_a_1"], dtype=rb[seed][position]["dtype"]).reshape(-1, s_a_dim)
        s_1_started = extract_s_1_started(torch.from_numpy(s_a_1_parent))
        parent_out_time = rb[seed][position]["out_time"]

        nested_ids = list(set([position] + nested_experiences(position, rb[seed])))   # identical to latest_experiences
        started_ids = started_experiences(position, rb[seed])
        group_sizes.append(len(nested_ids) + len(started_ids))

        epsilon = 1e-6
        raw = [max(rb[seed][g]["out_time"] - rb[seed][g]["queue_time"], epsilon) for g in nested_ids]
        raw += [max(parent_out_time - rb[seed][g]["queue_time"], epsilon) for g in started_ids]
        raw = torch.tensor(raw, dtype=torch.float32)
        weights_seed = raw / raw.sum()

        for widx, (gid, started) in enumerate([(g, False) for g in nested_ids] + [(g, True) for g in started_ids]):
            exp = rb[seed][gid]
            s0 = torch.from_numpy(np.fromfile(exp["s_a_0"], dtype=exp["dtype"]).reshape(-1, s_a_dim))
            s1 = s_1_started if started else torch.from_numpy(np.fromfile(exp["s_a_1"], dtype=exp["dtype"]).reshape(-1, s_a_dim))
            s0_list.append(s0.view(-1, s_a_dim)); s1_list.append(s1.view(-1, s_a_dim))
            s0_sizes.append(s0.shape[0]); s1_sizes.append(s1.shape[0])
            r_event_list.append(torch.tensor(float(exp["r_event"]), dtype=torch.float32).view(1, 1))
            r_group_list.append(torch.tensor(float(r_system), dtype=torch.float32).view(1, 1))
            r_elements_event = torch.as_tensor(exp["r_elements"][:3], dtype=torch.float32).view(1, -1)
            r_elements_list.append(torch.cat([r_elements_event, r_elements_system], dim=1))
            weights_list.append(weights_seed[widx].view(1, 1))
            if with_candidate_info:
                s0_all = torch.from_numpy(np.fromfile(exp["s_a_0_all"], dtype=exp["dtype"]).reshape(-1, s_a_dim))
                s0_all_list.append(s0_all); s0_all_sizes.append(s0_all.shape[0])
                logp_list.append(torch.tensor(float(exp["log_prob"]), dtype=torch.float32).view(1, 1))

    r_event = torch.cat(r_event_list, dim=0)
    gammas = torch.full_like(r_event, gamma)
    return (torch.cat(s0_list, dim=0),
            torch.cat(logp_list, dim=0) if with_candidate_info else None,
            torch.cat(s0_all_list, dim=0) if with_candidate_info else None,
            torch.cat(s1_list, dim=0),
            r_event,
            torch.cat(r_group_list, dim=0),
            torch.cat(r_elements_list, dim=0),
            group_sizes, s0_sizes,
            s0_all_sizes if with_candidate_info else None,
            s1_sizes, gammas,
            torch.cat(weights_list, dim=0))
