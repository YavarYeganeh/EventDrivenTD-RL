"""
Generic dispatching runtime: the bridge between an event-driven simulator and the RL core.

A simulator calls ``DispatchRuntime.decide(...)`` whenever a resource (decision point) must choose among candidates,
and ``DispatchRuntime.no_candidate(...)`` when a resource asks but nothing is available. It reports event timing with
``KPITracker`` (``start_processing`` / ``end_processing``) and system indicators with ``KPITracker.update``.

The runtime then

    * instantiates / synchronizes the policy (warm-up rule before the policy is enabled, the RL agent afterwards),
    * selects the candidate(s),
    * builds started and completed experiences and writes them to the shared-memory replay buffer (training),
      or to an in-memory list (offline data collection),
    * records decisions and KPIs for evaluation.

This mirrors the flow of a dispatching handler: at every decision of a resource, the previous experience of that
resource is completed (its next state is the current candidate set) and a new one is started.
"""

from __future__ import annotations

import bisect
import math
from dataclasses import dataclass, field
from typing import Any, Callable, Optional, Sequence

import torch

from framework.agent import instantiate_agent
from framework.encoder import d_a, d_s, d_s_a
from framework.replay_buffer import register_completed_experience, register_started_experience
from framework.reward import Aggregator, extract, extract_started


HEURISTICS = {"random", "fifo", "spt"}


class KPITracker:
    """
    Event timing per resource and system indicators over time.

    Indicators (step functions of time, recorded at every change):
        moves : cumulative completed operations
        end   : cumulative completed flows (jobs/patients leaving the system)
        wl    : workload indicator (e.g. WIP or remaining work in the system)
        sat   : utilization of the resources
    """

    def __init__(self) -> None:
        self._events: dict[str, dict[str, float]] = {}
        self._times: list[float] = [0.0]
        self._values: list[tuple[float, float, int, int]] = [(0.0, 0.0, 0, 0)]  # (sat, wl, moves, end)
        self.moves = 0
        self.end = 0
        self._pruned = False

    # ---- event timing ----
    def _ev(self, entity):
        return self._events.setdefault(entity, {"queue_time": -2.0, "in_time": -2.0, "out_time": -2.0, "idle_time": -2.0})

    def start_event(self, entity: str, queue_time: float, idle_time: float, in_time: float) -> None:
        ev = self._ev(entity)
        ev["queue_time"], ev["idle_time"], ev["in_time"], ev["out_time"] = queue_time, idle_time, in_time, -2.0

    def end_event(self, entity: str, out_time: float) -> None:
        self._ev(entity)["out_time"] = out_time

    def event_times(self, entity: str) -> dict[str, float]:
        return dict(self._ev(entity))

    def reset_event(self, entity: str) -> None:
        self._events[entity] = {"queue_time": -2.0, "in_time": -2.0, "out_time": -2.0, "idle_time": -2.0}

    # ---- indicators ----
    def update(self, now: float, sat: float, wl: float, moves_inc: int = 0, end_inc: int = 0) -> None:
        self.moves += int(moves_inc)
        self.end += int(end_inc)
        value = (float(sat), float(wl), self.moves, self.end)
        if self._times and now == self._times[-1]:
            self._values[-1] = value
        else:
            self._times.append(float(now))
            self._values.append(value)

    def indicators_at(self, t: float) -> dict[str, float]:
        i = bisect.bisect_right(self._times, t) - 1
        if i < 0 and self._pruned:
            raise ValueError(f"indicator history before t={t} was pruned (increase the system's kpi_history)")
        sat, wl, moves, end = self._values[max(i, 0)]
        return {"sat": sat, "wl": wl, "moves": moves, "end": end}

    def prune(self, before: float) -> None:
        """Drop indicator history older than ``before`` (keeps memory bounded in long runs)."""
        i = bisect.bisect_right(self._times, before) - 1
        if i > 0:
            del self._times[:i]
            del self._values[:i]
            self._pruned = True


@dataclass
class RuntimeConfig:
    training_mode: bool = False            # write experiences to the shared replay buffer
    collect_offline: bool = False          # keep completed experiences in memory (offline dataset)
    agent_type: str = "fifo"               # policy after initialization
    warmup_agent: str = "fifo"             # policy before initialization (warm-up / prefill)
    load_policy: bool = False
    policy_path: str = ""
    precision: torch.dtype = torch.float32
    hidden_dim: int = 1024
    dropout: float = 0.1
    use_constraint_bias: bool = True
    device: str = "cpu"
    scenario_id: Any = 0
    skip_system_reward: bool = False       # segment sampler computes system rewards in the trainer
    reward_weights: dict = field(default_factory=lambda: dict(alpha=1, beta=1, zeta=1, gamma=1, delta=1, phi=1))
    constraint_term: bool = True


class DispatchRuntime:

    def __init__(self, config: RuntimeConfig, kpi: KPITracker, rb=None, cmd=None, rb_cap: int = 0, mm_dir: str = "") -> None:
        self.config = config
        self.kpi = kpi
        self.rb, self.cmd, self.rb_cap, self.mm_dir = rb, cmd, rb_cap, mm_dir
        self.n_completed = 0           # completed experiences written to the replay buffer

        w = config.reward_weights
        self.agg = Aggregator(alpha=w["alpha"], beta=w["beta"], zeta=w["zeta"], gamma=w["gamma"], delta=w["delta"],
                              phi=w["phi"], constraint_term=config.constraint_term, dtype=torch.float32)

        self.agent = self._make_agent(config.warmup_agent, explore=False)
        self.policy_enabled = False
        self.policy_sync = False   # attribute name used by framework.agent.load_chpt_mixed
        self.collecting_experiences = False

        self._pending: dict[str, dict[str, Any]] = {}       # entity -> data of its started experience
        self.offline_experiences: list[dict[str, Any]] = []  # collect_offline mode
        self.decisions = 0
        self.decision_log: list[tuple[float, str, int, int]] = []  # (time, entity, n_candidates, n_selected)

    # ------------------------------------------------------------------ policy
    def _make_agent(self, agent_type: str, explore: bool):
        return instantiate_agent(
            agent_type,
            input_dim=d_s_a,
            state_dim=d_s,
            hidden_dim=self.config.hidden_dim,
            dropout=self.config.dropout,
            precision=self.config.precision,
            use_constraint_bias=self.config.use_constraint_bias,
            explore_mode=explore,
            device=self.config.device,
        )

    def enable_policy(self) -> None:
        """Switch from the warm-up rule to the configured policy and start collecting experiences."""
        self.agent = self._make_agent(self.config.agent_type, explore=self.config.training_mode)
        self.policy_enabled = True
        self.collecting_experiences = self.config.training_mode or self.config.collect_offline
        if self.config.load_policy and self.config.agent_type not in HEURISTICS:
            self.policy_sync = True

    def request_sync(self) -> None:
        if self.policy_enabled and self.config.load_policy and self.config.agent_type not in HEURISTICS:
            self.policy_sync = True

    def _maybe_sync(self) -> None:
        if self.policy_sync:
            self.agent.load_chpt(self.config.policy_path, self)  # resets self.policy_sync
            self.policy_sync = False

    # ------------------------------------------------------------------ decisions
    @torch.no_grad()
    def decide(
        self,
        entity: str,
        s_a: torch.Tensor,
        candidates: Sequence[Any],
        now: float,
        batch: bool = False,
        batch_max: Optional[int] = None,
        event_times: Optional[Callable[[list[int]], tuple[float, float]]] = None,
    ) -> list[int]:
        """
        Select candidate(s) for ``entity``. ``s_a`` has one row per candidate.
        ``event_times(selected_ids) -> (idle_time, process_time)`` gives the expected times of the started event
        (used by the event reward of started-but-unfinished experiences).
        Returns the list of selected candidate indices.
        """

        self._maybe_sync()
        s_a = s_a.to(dtype=self.config.precision)

        if batch:
            batch_max = max(int(batch_max or 1), 1)
            # the agents take all candidates when n <= batch_max (forced pick)
            idx, state_action_rep, probs = self.agent.select(s_a=s_a, batch_list=list(candidates), batch=True, batch_max=batch_max)
            selected = [int(i) for i in idx]
        else:
            i, state_action_rep, probs = self.agent.select(s_a=s_a, batch_list=list(candidates), batch=False)
            selected = [int(i)]

        probs = torch.as_tensor(probs, dtype=torch.float64).reshape(-1)
        self.decisions += 1
        self.decision_log.append((float(now), entity, len(candidates), len(selected)))

        if self.collecting_experiences:
            self._complete_previous(entity, s_a, now)
            idle_time, process_time = event_times(selected) if event_times else (0.0, 0.0)
            started = extract_started(entity, now, self.agg, state_action_rep.reshape(-1, d_s_a).float().cpu(),
                                      probs.float().cpu(), s_a.float().cpu(), idle_time, process_time)
            self._start(entity, started)

        return selected

    def no_candidate(self, entity: str, state: torch.Tensor, now: float) -> None:
        """A resource asked for work but had no candidate: its running experience ends here (next state = state)."""

        if self.collecting_experiences and entity in self._pending:
            s_a_1 = torch.cat([state.reshape(1, d_s).float(), torch.zeros((1, d_a))], dim=-1)
            self._complete_previous(entity, s_a_1, now)

    # ------------------------------------------------------------------ experiences
    def _start(self, entity: str, started: dict[str, Any]) -> None:
        if self.config.training_mode:
            position = register_started_experience(started, self.rb, self.cmd, self.rb_cap, self.mm_dir, self.config.scenario_id)
            self._pending[entity] = {"position": position, "started": started}
        else:
            self._pending[entity] = {"position": None, "started": started}

    def _complete_previous(self, entity: str, s_a_1: torch.Tensor, now: float) -> None:
        pending = self._pending.pop(entity, None)
        if pending is None:
            return
        st = pending["started"]
        completed = extract(self.kpi, entity, now, self.agg, st["s_a_0"], torch.exp(torch.as_tensor(st["log_prob"])).reshape(1),
                            st["s_a_0_all"], s_a_1.float().cpu(), skip_system=self.config.skip_system_reward)
        if completed is not None:
            completed["log_prob"] = st["log_prob"]  # keep the exact behavior log-prob of the started experience

        if self.config.training_mode:
            position = pending["position"]
            slot = self.rb[position]
            # the circular buffer may have overwritten this slot in the meantime
            if slot["active"] and not slot["Completed"] and slot["entity_name"].decode("utf-8") == entity[:64] \
                    and math.isclose(float(slot["queue_time"]), float(st["queue_time"])):
                register_completed_experience(completed, self.rb, position, self.mm_dir, self.config.scenario_id)
                self.n_completed += completed is not None
        elif self.config.collect_offline and completed is not None:
            self.offline_experiences.append(completed)

    # ------------------------------------------------------------------ results
    def summary(self) -> dict[str, Any]:
        n = len(self.decision_log)
        return {
            "decisions": n,
            "mean_candidates": (sum(d[2] for d in self.decision_log) / n) if n else 0.0,
        }
