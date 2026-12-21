"""
A small, generic SimPy engine for dispatching problems (re-entrant job shops, service networks, ...).

Flows (jobs, patients, orders) of several types follow a route of steps. Each step needs one resource of a resource
group. When a resource is free it requests work: the RL policy chooses among the flows waiting in the queue of its
group (candidate set of variable size). Resources may need a setup when the setup family changes, may process
several flows at once (batch resources) and may fail. Steps may carry a time-window constraint (maximum waiting
time). Subclasses provide the arrival process, processing times, the encoding and optional adaptive behavior.

All randomness comes from ``numpy`` generators seeded by the scenario id, so a scenario is reproducible.
"""

from __future__ import annotations

import math
import os
import random
import json
from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np
import torch

from sim.config import SimulationConfig
from sim.dispatch import DispatchRuntime, KPITracker, RuntimeConfig
from sim.simpy_system import SimPyEventDrivenSystem


# --------------------------------------------------------------------------- structure
@dataclass
class Step:
    group: int               # resource group
    ptime: float             # mean processing time (per flow, or per batch for batch groups)
    family: int = 0          # setup / batch family
    window: float = 0.0      # max waiting time before this step (0 = no constraint)


@dataclass
class FlowType:
    index: int
    steps: list[Step]
    weight: float = 1.0      # share of arrivals
    priority: float = 0.0    # in [0, 1]


@dataclass
class Group:
    index: int
    n_resources: int
    batch_cap: int = 1                 # > 1: batch resource
    setup_time: float = 0.0            # time to change setup family
    mtbf: float = 0.0                  # mean time between failures (0 = no failures)
    mttr: float = 0.0                  # mean time to repair
    name: str = ""


class Flow:
    """A job / patient / order moving through its route."""

    __slots__ = ("id", "ftype", "step_idx", "release_time", "queue_entry", "last_out", "attrs")

    def __init__(self, fid: int, ftype: FlowType, now: float) -> None:
        self.id = fid
        self.ftype = ftype
        self.step_idx = 0
        self.release_time = now
        self.queue_entry = now
        self.last_out: Optional[float] = None
        self.attrs: dict[str, float] = {}

    @property
    def step(self) -> Step:
        return self.ftype.steps[self.step_idx]

    @property
    def progress(self) -> float:
        return self.step_idx / len(self.ftype.steps)

    # used by the FIFO heuristic
    def get_last_move_out_time(self) -> Optional[float]:
        return self.queue_entry


class Resource:
    __slots__ = ("name", "group", "setup", "busy", "down", "busy_since", "next_failure", "fatigue")

    def __init__(self, name: str, group: Group) -> None:
        self.name = name
        self.group = group
        self.setup = -1
        self.busy = False
        self.down = False
        self.busy_since = 0.0
        self.next_failure = math.inf
        self.fatigue = 0.0


# --------------------------------------------------------------------------- system
class ShopSystem(SimPyEventDrivenSystem):
    """
    Base class of the example systems. Subclasses implement

        build_structure()            -> (groups, flow_types)
        arrival_interval(now)        -> time to the next arrival
        processing_time(flows, res)  -> sampled processing time of a step
        state_vector()               -> torch tensor (d_s,)
        action_rows(res, flows)      -> torch tensor (n, d_a)

    and may override the hooks ``on_tick`` (periodic adaptive dynamics) and ``on_flow_exit``.
    """

    tick = 10.0                # period of the monitor (indicators, adaptive dynamics)
    kpi_history = 20000.0      # indicator history kept (time units); must exceed the longest experience/segment
    state_dim = 0
    action_dim = 0

    def __init__(self, config: SimulationConfig, control, experiences, params: dict[str, Any], runtime_cfg: RuntimeConfig,
                 rb=None, cmd=None, rb_cap: int = 0, mm_dir: str = "", output_dir: str = "") -> None:
        self.params = params
        super().__init__(config=config, control=control, experiences=experiences, env=None)

        seed = int(config.random_seed if config.random_seed is not None else 0)
        scen = int(config.scenario_id or 0)
        self.rng = np.random.default_rng([scen, seed, 7919])            # stochastic streams of the run
        self.scenario_rng = np.random.default_rng([scen, 104729])       # scenario characteristics (demand mix, load)
        run_seed = int(np.random.SeedSequence([scen, seed, 31]).generate_state(1)[0])
        random.seed(run_seed)                # random rule and FIFO/SPT tie-breaks
        np.random.seed(run_seed)             # numpy global stream (used by framework utilities)
        torch.manual_seed(run_seed)          # agent initialization and action sampling

        self.groups, self.flow_types = self.build_structure()
        self.resources = [Resource(f"{g.name or 'G'}{g.index:02d}_R{r:02d}", g) for g in self.groups for r in range(g.n_resources)]
        self.queues: list[list[Flow]] = [[] for _ in self.groups]
        self._wakeups = [self.env.event() for _ in self.groups]
        self._weights = np.array([ft.weight for ft in self.flow_types], dtype=float)
        self._weights /= self._weights.sum()
        self._next_id = 0
        self._version = 0
        self._state_cache, self._state_cache_key = None, None

        # statistics
        self.wip: list[Flow] = []
        self.done_cycle_times: list[float] = []
        self.done_flows = 0
        self.moves = 0
        self.violations = 0
        self.constrained_steps = 0
        self.waits: list[float] = []
        self.lost_flows = 0
        self.n_setups = 0
        self.stats_from = 0.0

        self.kpi = KPITracker()
        self.runtime = DispatchRuntime(runtime_cfg, self.kpi, rb=rb, cmd=cmd, rb_cap=rb_cap, mm_dir=mm_dir)
        self.output_dir = output_dir

        for res in self.resources:
            if res.group.mtbf > 0:
                res.next_failure = float(self.rng.exponential(res.group.mtbf))
            self.env.process(self._resource_process(res))
        self.env.process(self._arrival_process())
        self.env.process(self._monitor())
        self.initial_wip()

    # ------------------------------------------------------------------ to implement
    def build_structure(self):
        raise NotImplementedError

    def arrival_interval(self, now: float) -> float:
        raise NotImplementedError

    def processing_time(self, flows: list[Flow], res: Resource) -> float:
        raise NotImplementedError

    def state_vector(self) -> torch.Tensor:
        raise NotImplementedError

    def action_rows(self, res: Resource, flows: list[Flow]) -> torch.Tensor:
        raise NotImplementedError

    def on_tick(self, now: float) -> None:
        pass

    def on_flow_exit(self, flow: Flow, now: float) -> None:
        pass

    def initial_wip(self) -> None:
        pass

    def choose_flow_type(self) -> FlowType:
        return self.flow_types[int(self.rng.choice(len(self.flow_types), p=self._weights))]

    def eligible(self, res: Resource, queue: list[Flow]) -> list[Flow]:
        return queue

    def expected_ptime(self, flows: list[Flow], res: Resource) -> float:
        return flows[0].step.ptime

    def workload(self) -> float:
        """System workload indicator for the reward; larger must be better (here: negative WIP)."""
        return -float(len(self.wip))

    # ------------------------------------------------------------------ helpers
    def window_of(self, flow: Flow) -> float:
        """Maximum waiting time of the flow at its current step (0 = unconstrained)."""
        return flow.step.window

    def constraint_value(self, flow: Flow, now: float) -> float:
        w = self.window_of(flow)
        return (now - flow.queue_entry) / w if w > 0 else 0.0

    def utilization(self) -> float:
        return sum(r.busy for r in self.resources) / max(len(self.resources), 1)

    def touch(self) -> None:
        """Mark the system state as changed (invalidates the cached state vector)."""
        self._version += 1

    def cached_state(self) -> torch.Tensor:
        key = (self.env.now, self._version)
        if self._state_cache_key != key:
            self._state_cache = self.state_vector()
            self._state_cache_key = key
        return self._state_cache

    def encode(self, res: Resource, flows: list[Flow]) -> torch.Tensor:
        state = self.cached_state().reshape(1, -1)
        actions = self.action_rows(res, flows)
        return torch.cat([state.expand(actions.shape[0], -1), actions], dim=-1).float()

    def release(self, ftype: Optional[FlowType] = None, step_idx: int = 0) -> Flow:
        flow = Flow(self._next_id, ftype or self.choose_flow_type(), self.env.now)
        self._next_id += 1
        flow.step_idx = step_idx
        self.wip.append(flow)
        self._enqueue(flow)
        return flow

    def _enqueue(self, flow: Flow) -> None:
        flow.queue_entry = self.env.now
        self.touch()
        g = flow.step.group
        self.queues[g].append(flow)
        if not self._wakeups[g].triggered:
            self._wakeups[g].succeed()

    def remove_flow(self, flow: Flow) -> None:
        """Flow leaves the system without completing its route (e.g. abandonment)."""
        self.queues[flow.step.group].remove(flow)
        self.wip.remove(flow)
        self.lost_flows += 1
        self.touch()

    def _indicators(self, moves_inc=0, end_inc=0):
        self.touch()
        self.kpi.update(self.env.now, self.utilization(), self.workload(), moves_inc, end_inc)

    # ------------------------------------------------------------------ processes
    def _arrival_process(self):
        while True:
            yield self.env.timeout(self.arrival_interval(self.env.now))
            self.release()

    def _monitor(self):
        while True:
            yield self.env.timeout(self.tick)
            self.on_tick(self.env.now)
            self._indicators()
            if math.isfinite(self.kpi_history):
                self.kpi.prune(self.env.now - self.kpi_history)

    def _resource_process(self, res: Resource):
        env = self.env
        g = res.group
        while True:
            # failures happen between operations
            if env.now >= res.next_failure:
                res.down = True
                self._indicators()
                yield env.timeout(float(self.rng.exponential(g.mttr)))
                res.down = False
                res.next_failure = env.now + float(self.rng.exponential(g.mtbf))

            candidates = self.eligible(res, self.queues[g.index])
            if not candidates:
                self.runtime.no_candidate(res.name, self.cached_state(), env.now)
                if self._wakeups[g.index].triggered:
                    self._wakeups[g.index] = env.event()
                yield self._wakeups[g.index]
                continue

            batch = g.batch_cap > 1
            s_a = self.encode(res, candidates)

            def event_times(ids, res=res, candidates=candidates):
                fl = [candidates[i] for i in ids]
                setup = g.setup_time if (g.setup_time > 0 and res.setup != fl[0].step.family) else 0.0
                return setup, self.expected_ptime(fl, res)

            selected = self.runtime.decide(res.name, s_a, candidates, env.now, batch=batch, batch_max=g.batch_cap,
                                           event_times=event_times)
            flows = [candidates[i] for i in selected]
            if batch:  # a batch holds one family
                fam = flows[0].step.family
                flows = [f for f in flows if f.step.family == fam]

            self.touch()
            for f in flows:
                self.queues[g.index].remove(f)
                wait = env.now - f.queue_entry
                if env.now >= self.stats_from:
                    self.waits.append(wait)
                    w = self.window_of(f)
                    if w > 0:
                        self.constrained_steps += 1
                        self.violations += int(wait > w)

            setup = g.setup_time if (g.setup_time > 0 and res.setup != flows[0].step.family) else 0.0
            res.setup = flows[0].step.family
            self.n_setups += setup > 0
            ptime = self.processing_time(flows, res)

            res.busy = True
            res.busy_since = env.now
            self.kpi.start_event(res.name, env.now, setup, env.now + setup)
            self._indicators()
            yield env.timeout(setup + ptime)
            res.busy = False
            self.kpi.end_event(res.name, env.now)

            ended = 0
            for f in flows:
                f.last_out = env.now
                f.step_idx += 1
                self.moves += 1
                if f.step_idx >= len(f.ftype.steps):
                    self.wip.remove(f)
                    ended += 1
                    if env.now >= self.stats_from:
                        self.done_flows += 1
                        self.done_cycle_times.append(env.now - f.release_time)
                    self.on_flow_exit(f, env.now)
                else:
                    self._enqueue(f)
            self._indicators(moves_inc=len(flows), end_inc=ended)

    # ------------------------------------------------------------------ adapter interface
    def enable_policy_initialization(self) -> None:
        self.runtime.enable_policy()
        self._reset_stats()

    def request_policy_sync(self) -> None:
        self.runtime.request_sync()

    def completed_count(self) -> int:
        return self.runtime.n_completed

    def _reset_stats(self) -> None:
        self.stats_from = self.env.now
        self.done_cycle_times, self.done_flows, self.violations, self.constrained_steps = [], 0, 0, 0
        self.waits, self.lost_flows, self.n_setups = [], 0, 0
        self._moves_at_reset = self.moves

    def results(self) -> dict[str, Any]:
        span = max(self.env.now - self.stats_from, 1e-9)
        ct = np.array(self.done_cycle_times) if self.done_cycle_times else np.array([np.nan])
        return {
            "scenario_id": self.config.scenario_id,
            "seed": self.config.random_seed,
            "agent": self.runtime.config.agent_type,
            "policy_path": self.runtime.config.policy_path,
            "evaluated_time": span,
            "throughput_per_1000": 1000.0 * self.done_flows / span,
            "moves_per_1000": 1000.0 * (self.moves - getattr(self, "_moves_at_reset", 0)) / span,
            "mean_cycle_time": float(np.nanmean(ct)),
            "p90_cycle_time": float(np.nanpercentile(ct, 90)),
            "mean_wait": float(np.mean(self.waits)) if self.waits else 0.0,
            "constraint_violation_rate": self.violations / max(self.constrained_steps, 1),
            "lost_flows": self.lost_flows,
            "final_wip": len(self.wip),
            "setups_per_1000": 1000.0 * self.n_setups / span,
            **self.runtime.summary(),
        }

    def close(self) -> None:
        if self.output_dir and not self.config.training_mode:
            os.makedirs(self.output_dir, exist_ok=True)
            path = os.path.join(self.output_dir, f"results_scenario_{self.config.scenario_id}_seed_{self.config.random_seed if self.config.random_seed is not None else 0}.json")
            with open(path, "w") as f:
                json.dump(self.results(), f, indent=2)
            print(f"[{type(self).__name__}] results written to {path}")


# --------------------------------------------------------------------------- builder helpers
def runtime_config_from_args(sim_config: SimulationConfig, cli_args) -> RuntimeConfig:
    precision = {"float64": torch.float64, "float16": torch.float16, "bfloat16": torch.bfloat16}.get(
        getattr(cli_args, "precision", "float32"), torch.float32)
    return RuntimeConfig(
        training_mode=sim_config.training_mode,
        agent_type=getattr(cli_args, "agent", "fifo") or "fifo",
        warmup_agent=getattr(cli_args, "warmup_agent", "fifo") or "fifo",
        load_policy=sim_config.load_policy,
        policy_path=sim_config.policy_path,
        precision=precision,
        hidden_dim=int(getattr(cli_args, "latent_dim", 1024)),
        use_constraint_bias=not getattr(cli_args, "no_constraint_bias", False),
        scenario_id=sim_config.scenario_id,
        skip_system_reward=bool(getattr(cli_args, "skip_r_system", False)),
        reward_weights=dict(alpha=cli_args.r_alpha, beta=cli_args.r_beta, zeta=cli_args.r_zeta,
                            gamma=cli_args.r_gamma, delta=cli_args.r_delta, phi=cli_args.r_phi),
        constraint_term=not getattr(cli_args, "no_constraint_term", False),
    )


def build_shop_system(cls, params, config, cli_args, runtime_cfg=None):
    """Attach shared memory when launched by the trainer, otherwise use in-memory channels."""

    from sim.in_memory import InMemoryControlChannel, InMemoryExperienceStore
    from sim.shared_memory import SharedMemoryControlChannel, SharedMemoryExperienceStore
    from framework.replay_buffer import cmd_dtype, experience_dtype

    torch.set_num_threads(max(int(getattr(cli_args, "num_threads", 1) or 1), 1))

    rb = cmd = None
    rb_cap = 0
    mm_dir = getattr(cli_args, "mm_dir", "") or ""
    if config.training_mode and getattr(cli_args, "cmd_shm", ""):
        control = SharedMemoryControlChannel(name=cli_args.cmd_shm, dtype=cmd_dtype, owner=False)
        rb_cap = int(cli_args.rb_cap)
        experiences = SharedMemoryExperienceStore(name=cli_args.rb_shm, dtype=experience_dtype, shape=(rb_cap,),
                                                  owner=False, control=control)
        rb, cmd = experiences.array, control.array
        os.makedirs(mm_dir, exist_ok=True)
    else:
        control = InMemoryControlChannel()
        experiences = InMemoryExperienceStore(control)

    runtime_cfg = runtime_cfg or runtime_config_from_args(config, cli_args)
    return cls(config, control, experiences, params, runtime_cfg, rb=rb, cmd=cmd, rb_cap=rb_cap, mm_dir=mm_dir,
               output_dir=getattr(cli_args, "output_dir", "") or "")
