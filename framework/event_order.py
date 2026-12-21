"""Chronological order of the events in each sampled group, for the order-dependent baselines (RUDDER, sequence TD).

framework/sampler.py and framework/weighted_aggregation.py are NOT modified. The two wrappers call the unchanged
samplers and observe their parent/segment selection through a temporary hook, then rebuild each group's event ids
with the same helper functions and the same expressions, so the returned batch is exactly what the sampler returned.
Order = queue_time ascending, ties broken by the sampler's (buffer) order. Every call verifies the alignment:
group sizes, per-event selected-row counts (from the stored files) and, on the weighted paths, the duration weights
(Eq. 14 segment weights or Eq. 13 parent weights).
The simulators are idle during gradient steps (run_envs returns only when all report cmd == 2), so the buffer
cannot change between the sampler's selection and the rebuild.
"""
import os
from contextlib import contextmanager

import numpy as np
import torch

import framework.sampler as _S
import framework.weighted_aggregation as _W
from framework.reward_redistribution import decision_order


@contextmanager
def _hook(module, name, make_wrapper):
    original = getattr(module, name)
    setattr(module, name, make_wrapper(original))
    try:
        yield
    finally:
        setattr(module, name, original)


def _rows(path, dtype, s_a_dim):
    return os.path.getsize(path) // (np.dtype(dtype).itemsize * s_a_dim)


def _check(groups, group_sizes, s0_sizes, s_a_dim, agg_weights=None):
    assert [len(g["ids"]) for g in groups] == [int(x) for x in group_sizes], "event_order: group sizes differ from the sampler"
    rows = []
    for g in groups:
        rec = g["records"]
        for i in g["ids"]:
            rows.append(_rows(rec[i]["s_a_0"].decode() if isinstance(rec[i]["s_a_0"], bytes) else str(rec[i]["s_a_0"]),
                              rec[i]["dtype"].decode() if isinstance(rec[i]["dtype"], bytes) else str(rec[i]["dtype"]), s_a_dim))
    assert rows == [int(x) for x in s0_sizes], "event_order: per-event row counts differ from the sampler"
    if agg_weights is not None:
        w = torch.cat([g["weights"] for g in groups]).view(-1, 1)
        assert torch.equal(w, agg_weights.cpu().view(-1, 1)), "event_order: duration weights differ from the sampler"


def segment_experiences_ordered(rb, **kwargs):
    """framework.sampler.segment_experiences (mean aggregation path) + per-group chronological order."""
    groups = []

    def make_wrapper(original):
        def wrapped(records, *a, **k):
            out = original(records, *a, **k)
            seg_start_time, _, seg_end_time, _, _, _ = out
            nested_ids = _S.segment_nested(records, seg_start_time, seg_end_time)
            started_ids = _S.segment_started(records, seg_start_time, seg_end_time)
            # Eq. 14 duration weights, same expressions as segment_experiences(with_agg_weights=True); used only for the check
            raw = [max(float(records[g]["out_time"]) - float(records[g]["queue_time"]), 1e-6) for g in nested_ids]
            raw += [max(float(seg_end_time) - float(records[g]["queue_time"]), 1e-6) for g in started_ids]
            raw = torch.tensor(raw, dtype=torch.float32).view(-1, 1)
            groups.append(dict(records=records, ids=nested_ids + started_ids, weights=raw / raw.sum()))
            return out
        return wrapped

    with _hook(_S, "sample_segment", make_wrapper):
        data = _S.segment_experiences(rb, **kwargs)
    s_a_dim = kwargs.get("s_a_dim", _S.d_s_a)
    _check(groups, data[7], data[8], s_a_dim, agg_weights=data[12] if kwargs.get("with_agg_weights", False) else None)
    orders = [decision_order(g["records"]["queue_time"][g["ids"]]) for g in groups]
    return data, orders


def latest_experiences_full_ordered(rb, cmd, **kwargs):
    """framework.weighted_aggregation.latest_experiences_full (duration-weighted path) + per-group chronological order."""
    groups = []

    def make_wrapper(original):
        def wrapped(seed, cmd_, rb_, *a, **k):
            pos = original(seed, cmd_, rb_, *a, **k)
            records = rb_[seed]
            position = pos % len(records)                                         # as latest_experiences_full
            nested_ids = list(set([position] + _W.nested_experiences(position, rb_[seed])))
            started_ids = _W.started_experiences(position, rb_[seed])
            parent_out_time = records[position]["out_time"]
            raw = [max(records[g]["out_time"] - records[g]["queue_time"], 1e-6) for g in nested_ids]
            raw += [max(parent_out_time - records[g]["queue_time"], 1e-6) for g in started_ids]
            raw = torch.tensor(raw, dtype=torch.float32)
            groups.append(dict(records=records, ids=nested_ids + started_ids, weights=raw / raw.sum()))
            return pos
        return wrapped

    with _hook(_W, "find_last_valid", make_wrapper):
        data = _W.latest_experiences_full(rb, cmd, **kwargs)
    s_a_dim = kwargs.get("s_a_dim", _W.d_s_a)
    _check(groups, data[7], data[8], s_a_dim, agg_weights=data[12])
    orders = [decision_order(g["records"]["queue_time"][g["ids"]]) for g in groups]
    return data, orders
