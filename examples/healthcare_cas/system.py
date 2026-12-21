"""
Synthetic healthcare complex adaptive system (SimPy).

Decisions: when a staff member / equipment unit is free it chooses which waiting patient(s) to serve next (the lab
analyzer chooses a batch of samples).

Adaptive dynamics (see structure.py): deterioration while waiting, abandonment, reputation-driven demand with a
daily cycle, staff fatigue and re-visits.

Encoding (one row per candidate = [state | action]):

    state  (3G + 10): queue length per group, busy share per group, mean fatigue per group, patients in the system
                      per acuity level, reputation, current arrival intensity, time of day (sin, cos), utilization
    action (P + G + 20): acuity (one-hot), pathway (one-hot), pathway progress, service time, time-window constraint
                      value (wait / target of the acuity), waiting time, severity, deteriorations, remaining patience,
                      remaining steps, queue of the next group, resource group (one-hot), batchable flag, batch
                      capacity, family / modality (one-hot), setup match (no changeover needed)
"""

from __future__ import annotations

import math

import numpy as np
import torch

from examples.common.shop import FlowType, Group, ShopSystem, Step
from examples.healthcare_cas.structure import ACUITY_MIX, N_ACUITY, N_FAMILIES, TARGET_WAIT, generate

Q_SCALE = 20.0
WIP_SCALE = 100.0
WAIT_SCALE = 240.0
BATCH_SCALE = 8.0


class HealthcareCAS(ShopSystem):

    tick = 5.0

    # ------------------------------------------------------------------ structure
    def build_structure(self):
        desc = generate(self.params["preset"], self.params["structure_seed"])
        self.desc = desc
        groups = [Group(index=g["index"], n_resources=g["n_resources"], batch_cap=g["batch_cap"], setup_time=g["setup_time"],
                        name=g["name"][:4]) for g in desc["groups"]]
        pathways = [FlowType(index=f["index"], steps=[Step(**s) for s in f["steps"]], weight=f["weight"])
                    for f in desc["pathways"]]
        mix = self.scenario_rng.dirichlet(np.ones(len(pathways)) * 4.0)
        for ft, m in zip(pathways, mix):
            ft.weight *= m

        self.G, self.P = len(groups), len(pathways)
        self.base_rate = desc["arrivals_per_day"] / 1440.0 * float(self.params.get("demand", self.scenario_rng.uniform(0.9, 1.1)))
        self.reputation = 0.7
        self._max_ptime = max(s.ptime for ft in pathways for s in ft.steps) * 2.0
        self._mean_route_len = float(np.mean([len(ft.steps) for ft in pathways]))
        self.deteriorations = 0
        self.revisits = 0
        return groups, pathways

    # ------------------------------------------------------------------ patients
    def release(self, ftype=None, step_idx=0):
        flow = super().release(ftype, step_idx)
        a = int(self.rng.choice(N_ACUITY, p=ACUITY_MIX)) + 1
        flow.attrs.update(acuity=a, severity=1.0, deteriorated=0.0,
                          patience=float(self.rng.lognormal(math.log(180.0), 0.4)) if a >= 4 else math.inf)
        self._set_window(flow)
        return flow

    def _set_window(self, flow):
        # target waiting time of the current step depends on the acuity (re-evaluated when acuity changes)
        flow.attrs["target"] = TARGET_WAIT[int(flow.attrs["acuity"]) - 1]

    def window_of(self, flow):
        return flow.attrs.get("target", 60.0)

    # ------------------------------------------------------------------ adaptive dynamics
    def arrival_interval(self, now):
        # non-homogeneous Poisson by thinning: daily cycle (peak in the afternoon) x reputation-driven demand
        lam_max = self.base_rate * 1.6
        t = now
        while True:
            t += float(self.rng.exponential(1.0 / lam_max))
            if self.rng.random() < self.intensity(t) / lam_max:
                return t - now

    def intensity(self, t):
        day = (t % 1440.0) / 1440.0
        cycle = 1.0 + 0.45 * math.sin(2 * math.pi * (day - 0.375))
        return self.base_rate * cycle * (0.75 + 0.5 * self.reputation)

    def on_tick(self, now):
        dt = self.tick
        recent = []
        for queue in list(self.queues):
            for f in list(queue):
                ratio = self.constraint_value(f, now)
                recent.append(min(ratio, 3.0))
                # deterioration hazard grows with the wait relative to the target
                if f.attrs["acuity"] > 1 and self.rng.random() < 1 - math.exp(-dt * 0.0004 * min(ratio, 4.0) ** 2):
                    f.attrs["acuity"] -= 1
                    f.attrs["severity"] *= 1.3
                    f.attrs["deteriorated"] += 1
                    f.attrs["patience"] = math.inf
                    self._set_window(f)
                    self.deteriorations += 1
                # abandonment of low-acuity patients before the physician assessment
                if f.step_idx <= 1 and (now - f.release_time) > f.attrs["patience"]:
                    self.remove_flow(f)
                    self.reputation = max(self.reputation - 0.01, 0.0)
        if recent:
            score = 1.0 - min(float(np.mean(recent)) / 2.0, 1.0)
            self.reputation = 0.98 * self.reputation + 0.02 * score
        # staff fatigue: grows while busy, recovers while idle
        for r in self.resources:
            r.fatigue = min(r.fatigue + dt / 480.0, 1.0) if r.busy else max(r.fatigue - dt / 120.0, 0.0)

    def processing_time(self, flows, res):
        f = flows[0]
        sev = float(np.mean([x.attrs["severity"] for x in flows]))
        return float(f.step.ptime * sev * (1.0 + 0.3 * res.fatigue) * self.rng.lognormal(0.0, 0.25))

    def expected_ptime(self, flows, res):
        return float(flows[0].step.ptime * flows[0].attrs["severity"] * (1.0 + 0.3 * res.fatigue))

    def eligible(self, res, queue):
        if res.group.batch_cap > 1 and queue:
            fams = {}
            for f in queue:
                fams.setdefault(f.step.family, []).append(f)
            return max(fams.values(), key=len)
        return queue

    def on_flow_exit(self, flow, now):
        # long waits -> more likely to come back later
        waited = (now - flow.release_time) - sum(s.ptime for s in flow.ftype.steps)
        p_return = min(0.02 + 0.10 * max(waited, 0.0) / 600.0, 0.25)
        if self.rng.random() < p_return:
            self.revisits += 1
            self.env.process(self._revisit(flow.ftype, float(self.rng.uniform(720, 2880))))

    def _revisit(self, ftype, delay):
        yield self.env.timeout(delay)
        f = self.release(ftype)
        f.attrs["acuity"] = max(int(f.attrs["acuity"]) - 1, 1)
        self._set_window(f)

    def _reset_stats(self):
        super()._reset_stats()
        self.deteriorations, self.revisits = 0, 0

    def results(self):
        out = super().results()
        out.update(deteriorations_per_1000=1000.0 * self.deteriorations / out["evaluated_time"],
                   revisits=self.revisits, reputation=self.reputation)
        return out

    # ------------------------------------------------------------------ encoding
    def state_vector(self):
        G = self.G
        now = self.env.now
        q = [len(x) / Q_SCALE for x in self.queues]
        busy, fat, count = np.zeros(G), np.zeros(G), np.zeros(G)
        for r in self.resources:
            busy[r.group.index] += r.busy
            fat[r.group.index] += r.fatigue
            count[r.group.index] += 1
        acu = np.zeros(N_ACUITY)
        for f in self.wip:
            acu[int(f.attrs.get("acuity", 3)) - 1] += 1
        day = (now % 1440.0) / 1440.0
        state = np.concatenate([q, busy / count, fat / count, acu / WIP_SCALE,
                                [self.reputation, self.intensity(now) / (2 * self.base_rate),
                                 math.sin(2 * math.pi * day), math.cos(2 * math.pi * day), self.utilization()]])
        return torch.as_tensor(state, dtype=torch.float32)

    def action_rows(self, res, flows):
        G, P = self.G, self.P
        now = self.env.now
        g = res.group
        rows = np.zeros((len(flows), N_ACUITY + P + 9 + G + 2 + N_FAMILIES + 1), dtype=np.float32)
        log_max = math.log1p(self._max_ptime)
        for i, f in enumerate(flows):
            s = f.step
            nxt = f.ftype.steps[f.step_idx + 1].group if f.step_idx + 1 < len(f.ftype.steps) else None
            rows[i, int(f.attrs["acuity"]) - 1] = 1.0
            c = N_ACUITY
            rows[i, c + f.ftype.index] = 1.0; c += P
            rows[i, c] = f.progress
            rows[i, c + 1] = math.log1p(s.ptime * f.attrs["severity"]) / log_max          # service time (pt_id)
            rows[i, c + 2] = self.constraint_value(f, now)                                 # constraint (constraint_id)
            rows[i, c + 3] = min((now - f.queue_entry) / WAIT_SCALE, 5.0)
            rows[i, c + 4] = f.attrs["severity"] - 1.0
            rows[i, c + 5] = min(f.attrs["deteriorated"], 3.0) / 3.0
            pat = f.attrs["patience"]
            rows[i, c + 6] = 1.0 if math.isinf(pat) else max(pat - (now - f.release_time), 0.0) / 300.0
            rows[i, c + 7] = (len(f.ftype.steps) - f.step_idx) / self._mean_route_len
            rows[i, c + 8] = len(self.queues[nxt]) / Q_SCALE if nxt is not None else 0.0
            c += 9
            rows[i, c + g.index] = 1.0; c += G
            rows[i, c] = float(g.batch_cap > 1)                                            # batchable_id
            rows[i, c + 1] = g.batch_cap / BATCH_SCALE                                     # batch_max_id
            c += 2
            rows[i, c + min(s.family, N_FAMILIES - 1)] = 1.0
            rows[i, c + N_FAMILIES] = float(g.setup_time > 0 and res.setup == s.family)    # no changeover needed
        return torch.from_numpy(rows)
