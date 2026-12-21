"""
Synthetic fab system adapter (SimPy).

Decisions: when a tool is free it chooses which waiting flow(s) to process next (batch tools choose up to their
batch capacity among flows of one family).

Encoding (one row per candidate = [state | action]):

    state  (3G + P + 8): queue length per tool group, busy share per group, down share per group, WIP per flow type,
                         WIP route-progress histogram (5 bins), total WIP, utilization, flows close to a window limit
    action (P + G + 15): flow type (one-hot), route progress, processing time, setup match, time-window constraint
                         value, waiting time, priority, remaining steps, queue of the next group, priority-class
                         flag, tool group (one-hot), batchable flag, batch capacity, family (one-hot)
"""

from __future__ import annotations

import math

import numpy as np
import torch

from examples.common.shop import FlowType, Group, ShopSystem, Step
from examples.synthetic_fab.structure import N_FAMILIES, REWORK, SETUP_SHARE, dims, generate

Q_SCALE = 20.0
WIP_SCALE = 200.0
WAIT_SCALE = 600.0
BATCH_SCALE = 8.0


class SyntheticFab(ShopSystem):

    tick = 10.0

    # ------------------------------------------------------------------ structure
    def build_structure(self):
        desc = generate(self.params["preset"], self.params["structure_seed"])
        groups = [Group(index=g["index"], n_resources=g["n_resources"], batch_cap=g["batch_cap"], setup_time=g["setup_time"],
                        mtbf=g["mtbf"], mttr=g["mttr"], name="TG") for g in desc["groups"]]
        flow_types = [FlowType(index=f["index"], steps=[Step(**s) for s in f["steps"]], weight=f["weight"], priority=f["priority"])
                      for f in desc["flow_types"]]

        # scenario: demand mix and load level
        mix = self.scenario_rng.dirichlet(np.ones(len(flow_types)) * 4.0)
        for ft, m in zip(flow_types, mix):
            ft.weight = ft.weight * m
        self.load_factor = float(self.params.get("load", self.scenario_rng.uniform(0.85, 0.95)))
        self.n_rework = 0

        self.G, self.P = len(groups), len(flow_types)
        self._max_ptime = max(s.ptime for ft in flow_types for s in ft.steps)
        self._mean_route_len = float(np.mean([len(ft.steps) for ft in flow_types]))
        self._set_arrival_rate(groups, flow_types)
        return groups, flow_types

    def _set_arrival_rate(self, groups, flow_types):
        w = np.array([ft.weight for ft in flow_types])
        w = w / w.sum()
        load = np.zeros(len(groups))
        for ft, wt in zip(flow_types, w):
            for s in ft.steps:
                g = groups[s.group]
                per_flow = s.ptime / (0.75 * g.batch_cap if g.batch_cap > 1 else 1.0)
                load[s.group] += wt * (per_flow + SETUP_SHARE * g.setup_time)
        avail = np.array([g.mtbf / (g.mtbf + g.mttr) for g in groups])
        cap = np.array([g.n_resources for g in groups]) * avail
        self.arrival_rate = self.load_factor / float(np.max(load / cap))
        self._raw_cycle = float(sum(wt * sum(s.ptime for s in ft.steps) for ft, wt in zip(flow_types, w)))

    def initial_wip(self):
        # start loaded: flows spread along their routes (shortens the warm-up)
        n = int(self.arrival_rate * self._raw_cycle * 2.0)
        for _ in range(n):
            ft = self.choose_flow_type()
            self.release(ft, step_idx=int(self.rng.integers(len(ft.steps))))

    # ------------------------------------------------------------------ dynamics
    def arrival_interval(self, now):
        return float(self.rng.exponential(1.0 / self.arrival_rate))

    def processing_time(self, flows, res):
        ptime = float(flows[0].step.ptime * self.rng.lognormal(0.0, 0.15))
        late = sum(self.constraint_value(f, self.env.now) > 1.0 for f in flows)   # started after the window
        if late:
            self.n_rework += late
            ptime *= 1.0 + REWORK * late / len(flows)
        return ptime

    def eligible(self, res, queue):
        if res.group.batch_cap > 1 and queue:
            # a batch holds a single family: offer the family with the most waiting flows
            fams = {}
            for f in queue:
                fams.setdefault(f.step.family, []).append(f)
            return max(fams.values(), key=len)
        return queue

    def _reset_stats(self):
        super()._reset_stats()
        self.n_rework = 0

    def results(self):
        out = super().results()
        out["rework_per_1000"] = 1000.0 * self.n_rework / out["evaluated_time"]
        return out

    # ------------------------------------------------------------------ encoding
    def state_vector(self):
        G, P = self.G, self.P
        q = [len(x) / Q_SCALE for x in self.queues]
        busy = np.zeros(G)
        down = np.zeros(G)
        count = np.zeros(G)
        for r in self.resources:
            busy[r.group.index] += r.busy
            down[r.group.index] += r.down
            count[r.group.index] += 1
        wip_type = np.zeros(P)
        hist = np.zeros(5)
        at_risk = 0
        now = self.env.now
        for f in self.wip:
            wip_type[f.ftype.index] += 1
            hist[min(int(f.progress * 5), 4)] += 1
        for queue in self.queues:
            for f in queue:
                at_risk += self.constraint_value(f, now) > 2 / 3
        state = np.concatenate([q, busy / count, down / count, wip_type / WIP_SCALE, hist / WIP_SCALE,
                                [len(self.wip) / WIP_SCALE, self.utilization(), at_risk / 10.0]])
        return torch.as_tensor(state, dtype=torch.float32)

    def action_rows(self, res, flows):
        G, P = self.G, self.P
        now = self.env.now
        g = res.group
        rows = np.zeros((len(flows), P + 9 + G + 2 + N_FAMILIES), dtype=np.float32)
        log_max = math.log1p(self._max_ptime)
        for i, f in enumerate(flows):
            s = f.step
            nxt = f.ftype.steps[f.step_idx + 1].group if f.step_idx + 1 < len(f.ftype.steps) else None
            c = 0
            rows[i, f.ftype.index] = 1.0; c = P
            rows[i, c] = f.progress
            rows[i, c + 1] = math.log1p(s.ptime) / log_max                                   # processing time (pt_id)
            rows[i, c + 2] = float(g.setup_time > 0 and res.setup == s.family)                # setup match
            rows[i, c + 3] = self.constraint_value(f, now)                                    # constraint (constraint_id)
            rows[i, c + 4] = min((now - f.queue_entry) / WAIT_SCALE, 5.0)
            rows[i, c + 5] = f.ftype.priority
            rows[i, c + 6] = (len(f.ftype.steps) - f.step_idx) / self._mean_route_len
            rows[i, c + 7] = len(self.queues[nxt]) / Q_SCALE if nxt is not None else 0.0
            rows[i, c + 8] = float(s.window > 0)
            c += 9
            rows[i, c + g.index] = 1.0; c += G
            rows[i, c] = float(g.batch_cap > 1)                                               # batchable_id
            rows[i, c + 1] = g.batch_cap / BATCH_SCALE                                        # batch_max_id
            c += 2
            rows[i, c + min(s.family, N_FAMILIES - 1)] = 1.0
        return torch.from_numpy(rows)

