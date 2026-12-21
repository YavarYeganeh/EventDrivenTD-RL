
<h2 align="center">
    Event-driven Reinforcement Learning for Long-horizon Control in Asynchronous, Discrete-event Systems
</h2>

---

<p align="center">
  <img src="img/new_layout.png" alt="EventDrivenTD-RL modular architecture" width="900"/>
</p>

<p align="center">
  <em>
    Modular event-driven RL architecture for policy interaction, representation, reward computation,
    replay, and training in asynchronous discrete-event systems.
  </em>
</p>

`EventDrivenTD-RL` is a modular reinforcement learning framework for systems where decisions are triggered by events
rather than fixed time steps. It targets long-horizon control with delayed feedback, variable candidate sets,
overlapping events and system-level objectives.

The repository contains the **generic RL framework** and **two synthetic cases**, runnable example systems built for
benchmarking:

| Synthetic case | What it is | Where a learned policy can gain |
|---|---|---|
| `examples.synthetic_fab` | A synthetic re-entrant flow line in the style of semiconductor manufacturing | family setups as long as the processing, tight waiting-time windows with rework, batch tools, failures |
| `examples.healthcare_cas` | A synthetic hospital acute-care network, modeled as a complex adaptive system | imaging changeovers, deterioration while waiting, abandonment, reputation-driven demand, fatigue, re-visits |

Both synthetic cases are generated from seeds and contain no real data. They are designed so that dispatching
decisions matter: simple rules (FIFO, SPT, random) ignore setups and the system state, and there is clear room for a
learned policy to improve throughput, cycle time and waiting time. They also serve as templates for connecting your
own simulator.

## Associated Paper

**Event-Driven Reinforcement Learning Enables Long-Horizon Control in Semiconductor Fabrication**

<p align="center">
    <a href="https://arxiv.org/abs/2606.10705">📄 Read the Paper (arXiv:2606.10705)</a>
</p>

The paper uses semiconductor manufacturing as a demanding application. This repository provides the reusable
framework only: it does not include proprietary data, industrial simulators or confidential scenarios.

## Quickstart

```bash
git clone https://github.com/YavarYeganeh/EventDrivenTD-RL.git
cd EventDrivenTD-RL
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt        # install the torch build that matches your CUDA first, if you use a GPU

# 1. run a dispatching rule on the synthetic fab case and look at the KPIs
python simulate.py --system examples.synthetic_fab --system_args "--preset small" \
    --agent fifo --horizon_time 2400 --output_dir results/first_run

# 2. train SAC online (simulation workers on CPU, learner on GPU if available)
python train_online.py --system examples.synthetic_fab --system_args "--preset small" \
    --algorithm sac --train_scenarios 0 1 2 3 4 5 6 7 --sim_duration 14400 --latent_dim 512

# 3. compare the trained policy with rules on unseen test scenarios
python evaluate.py --system examples.synthetic_fab --system_args "--preset small" --latent_dim 512 \
    --policies fifo spt random sac=results/online_training/<timestamp>/<run>/checkpoints/ckpt_final_<n>.pt \
    --scenarios 100 101 102 103 104 105 106 107 108 109
```

Replace `examples.synthetic_fab` by `examples.healthcare_cas` to run the same commands on the synthetic healthcare case.
Every system takes `--preset small|medium|large` and `--structure_seed <int>` in `--system_args`.

## Key Features

- Candidate-set action selection with variable action spaces (one row per candidate)
- Event-level and system-level rewards; group (segment or parent-event) temporal-difference aggregation
- Mean (Eq. 12) and duration-weighted (Eq. 13 by parent event, Eq. 14 by segment) TD aggregation
- Offline training from stored experience and online training through simulator interaction
- Started-but-unfinished events are part of the TD groups (bootstrapped from the window's end state)
- Parallel CPU simulation workers and a GPU learner coordinated through shared memory
- Value-based, conservative, implicit, policy-gradient and entropy-regularized backbones
- Credit-assignment baselines (return decomposition, RUDDER, sequence TD, PPO with GAE) to isolate the TD aggregation
- Heuristic baselines (random, FIFO, SPT) with an optional time-window constraint bias
- Generic system interface: SimPy-based example systems, and a small runtime for plugging in your own simulator

## Training Modes

<table>
  <tr>
    <td align="center" width="50%">
      <img src="img/12_offline_training.png" alt="Offline Training pipeline" width="100%"/>
      <br/>
      <strong>Offline training</strong>
    </td>
    <td align="center" width="50%">
      <img src="img/13_online_training.png" alt="Online Training pipeline" width="100%"/>
      <br/>
      <strong>Online training</strong>
    </td>
  </tr>
</table>

In **offline training** the policy is learned from a fixed dataset (`collect_offline.py` → `train_offline.py`).
In **online training** (`train_online.py`) one simulation worker per scenario runs on CPU and writes experiences to a
shared-memory replay buffer, while the learner samples event groups, updates the policy (GPU or CPU) and the workers
synchronize to the new checkpoint. Offline checkpoints can initialize online training (`--use_pretrained`).

| Mode | Experience source | Main use |
|---|---|---|
| Offline | Logged experience of behavior policies | Pretraining, conservative/implicit RL, model selection |
| Online | New simulator interaction | Fine-tuning, exploration, policy improvement |

## Supported RL Backbones

| `--algorithm` | Mode | Description |
|---|---|---|
| `dql` | online, offline | Double DQN with target network |
| `sac` | online | Discrete SAC over the candidate set, twin Q, automatic temperature |
| `ppo` (= `ppo_q`), `ppo_q_v` | online | Clipped policy gradient with a twin-Q (and V) baseline |
| `ppo --ppo_adv gae` | online | PPO with a V critic and GAE (baseline) |
| `sac --credit rd / rudder / seq` | online | Return decomposition, RUDDER, sequence TD (credit-assignment baselines) |
| `cql_q`, `cql_ac` | offline | Conservative Q-learning (Q-only and actor-critic) |
| `iql`, `iql_twin_q`, `iql_polyak` | offline | Implicit Q-learning variants |
| `random`, `fifo`, `spt` | rules | Heuristic baselines (`--agent` / `--policies`) |

TD aggregation (online): `--td_agg mean` (default, segments of `--segment_length`), `--td_agg weighted`
(duration weights in the segment), `--td_agg weighted --weighted_by event --sampler latest` (duration weights in the
latest parent event).

## The Synthetic Cases

Both synthetic cases are built on a small SimPy engine (`examples/common/shop.py`): flows of several types follow
routes of steps, each step needs a resource of a resource group, and a free resource asks the policy which waiting
flow(s) to take. The candidate rows include the features a good policy needs (setup match, waiting time relative
to the window, processing time, downstream queue, ...); the rules use only a few of them.

**Synthetic fab** (`examples/synthetic_fab`). Tool groups, flow types and re-entrant routes are drawn from a seed
(`--structure_seed`).
- About half of the single-flow tool groups need a setup when the family changes, and a setup takes 1 to 2 times
  the processing time. The tool groups are sized for a setup-aware schedule, so a policy that ignores setups
  (FIFO, SPT) loses capacity near the bottlenecks, and work in process grows.
- Steps after batch tools (and a few others) must start within 60-180 time units. A late start needs rework (the
  processing takes twice as long).
- Batch tools process several flows of one family, and tools fail at random.

| preset | tool groups (setup / batch) | flow types | tools | steps per route |
|---|---|---|---|---|
| small | 8 (4 / 1) | 3 | ~40 | ~17 |
| medium | 16 (9 / 2) | 6 | ~90 | ~34 |
| large | 30 (12 / 4) | 12 | ~290 | ~68 |

**Healthcare complex adaptive system** (`examples/healthcare_cas`). Triage, physicians, imaging, a batch lab
analyzer, treatment, specialists and discharge serve patients on synthetic pathways with re-assessments.
- Imaging is scarce and switches between three modalities. A changeover takes longer than an exam, so the exam
  order sets the imaging capacity.
- The system adapts while it runs. Waiting patients can deteriorate (higher acuity, and longer service for the rest
  of the stay), low-acuity patients abandon, and arrivals follow a daily cycle scaled by the hospital's reputation
  (recent waits versus targets). Staff slow down with fatigue, and patients who waited long return more often.
- The time-window constraint is the target waiting time of the patient's acuity level.

| preset | resource groups | staff / units | pathways | arrivals per day (nominal) |
|---|---|---|---|---|
| small | 7 | ~21 | 4 | 120 |
| medium | 7 | ~41 | 8 | 220 |
| large | 12 | ~82 | 14 | 450 |

Scenarios (`--scenario_id`, `--train_scenarios`, `--scenarios`) change the demand mix, load level and all random
streams. The structure stays fixed for a given `--preset` and `--structure_seed`. Keep training and test scenarios
disjoint (for example 0-7 for training, 100-109 for testing).

Evaluation metrics (`evaluate.py`, `simulate.py --output_dir`): throughput and completed operations per 1000
time units, mean and 90th-percentile cycle time, mean waiting time, constraint-violation rate, lost flows
(abandonment), final WIP, setups per 1000 time units, and rework (fab) or deteriorations (healthcare).

## Connecting Your Own System

A system adapter is a Python package with two functions:

```python
# my_system/__init__.py  -- keep the module light: no torch / framework imports at the top
def get_spec(system_args):
    return dict(
        state_dim=40,                  # shared state block of every candidate row
        state_action_dim=70,           # row width = state + candidate (action) features
        constraint_index=55,           # optional: normalized time-window feature (>= 1 means deadline reached)
        processing_time_index=52,      # optional: used by the SPT rule
        batchable_index=-1, batch_max_index=-1, batch_max_scale=1.0,   # optional batch-resource features
        reward_norm="",                # optional: JSON from tools/fit_reward_norm.py
    )

def build_system(config=None, cli_args=None, unknown_args=None):
    from my_system.system import MySystem          # heavy imports here
    ...
```

The simplest route is to subclass `examples.common.shop.ShopSystem`, as both examples do. For any other simulator,
use the dispatching runtime directly (`sim/dispatch.py`):

```python
selected = runtime.decide(resource_name, s_a, candidates, now, batch=False, event_times=...)  # at each decision
runtime.no_candidate(resource_name, state, now)        # a resource asked but nothing was available
kpi.start_event(resource_name, queue_time, idle_time, in_time); kpi.end_event(resource_name, out_time)
kpi.update(now, sat=utilization, wl=workload_indicator, moves_inc=..., end_inc=...)
```

The runtime selects candidates with the current policy, builds started/completed experiences with event and system
rewards, writes them to the replay buffer during training and synchronizes the policy checkpoint. The framework reads
the encoding sizes from the spec (`framework/system_spec.py`), so networks adapt to any system. Then fit the reward
normalization once:

```bash
python tools/fit_reward_norm.py --system my_system --system_args "..." --out my_system/reward_norm.json
```

## Code Structure

```text
.
├── simulate.py              simulation worker (training) / single evaluation run
├── train_online.py          online training: CPU simulation workers + learner
├── train_offline.py         offline training from a collected dataset
├── collect_offline.py       collect an offline dataset with behavior policies
├── evaluate.py              compare policies on test scenarios (mean ± 95% CI)
│
├── framework/               RL core (system independent)
│   ├── encoder.py           encoding contract (sizes and feature indices from the system spec)
│   ├── system_spec.py       loads a system adapter's spec
│   ├── replay_buffer.py     shared-memory replay buffer (started / completed experiences)
│   ├── sampler.py           segment, latest-parent and offline samplers
│   ├── weighted_aggregation.py   duration-weighted aggregation (Eq. 13)
│   ├── reward.py            event and system rewards, segment rewards
│   ├── reward_redistribution.py, event_order.py   credit-assignment baselines
│   ├── agent.py, agents/    agents (networks, selection, checkpoints) and rules
│   ├── algorithms/offline/, algorithms/online/
│   └── utils.py
│
├── sim/                     system interface, simulation worker, dispatching runtime, shared memory
├── examples/
│   ├── common/shop.py       SimPy engine shared by the examples
│   ├── synthetic_fab/
│   └── healthcare_cas/
├── tools/fit_reward_norm.py
└── tests/
```

## Command-Line Reference

The most used options (all scripts have `-h`):

| Script | Options |
|---|---|
| all | `--system`, `--system_args`, `--latent_dim` (network width; must match between training and evaluation) |
| `simulate.py` | `--agent`, `--load_agent --load_path`, `--scenario_id`, `--seed`, `--warmup_time`, `--horizon_time`, `--output_dir` |
| `train_online.py` | `--algorithm`, `--train_scenarios`, `--sim_duration`, `--sim_interval_time`, `--td_agg`, `--weighted_by`, `--sampler`, `--segment_length`, `--replay`, `--grad_steps`, `--rb_cap`, `--use_pretrained --load_path`, `--device`, `--r_*` reward weights |
| `collect_offline.py` | `--scenarios`, `--agents`, `--horizon_time`, `--data_path` |
| `train_offline.py` | `--algorithm`, `--data_path`, `--num_iterations`, `--num_sampled_seeds`, `--td_agg event|action`, `--device` |
| `evaluate.py` | `--policies` (rules, `agent=checkpoint` or a checkpoint path), `--scenarios`, `--horizon_time`, `--workers` |

Rewards: event reward `r_alpha·z(−process time) + r_beta·z(−idle time) + r_zeta·constraint penalty`; system reward
`r_gamma·z(Δ completed operations) + r_delta·z(Δ workload indicator) + r_phi·z(Δ completed flows)`.
`train_online.py` defaults to the constraint and system terms (`r_alpha = r_beta = r_phi = 0`).

### Typical workflow

```bash
# offline pretraining on rule-generated data
python collect_offline.py --system examples.healthcare_cas --system_args "--preset medium" \
    --scenarios 0 1 2 3 4 5 6 7 --data_path data/offline/hc_medium
python train_offline.py --algorithm cql_ac --data_path data/offline/hc_medium --num_iterations 50000

# online fine-tuning from the offline checkpoint
python train_online.py --system examples.healthcare_cas --system_args "--preset medium" --algorithm sac \
    --use_pretrained --load_path results/offline_training/<timestamp>/<run>/checkpoints/ckpt_final_50000.pt

# evaluation on unseen scenarios
python evaluate.py --system examples.healthcare_cas --system_args "--preset medium" \
    --policies fifo spt sac=results/online_training/<timestamp>/<run>/checkpoints/ckpt_final_<n>.pt \
    --scenarios 100 101 102 103 104
```

`train_offline.py` reads the system from the dataset (`dataset.json`), so it does not need `--system`.

Reproducibility: runs are seeded (`--seed`, scenario ids) and use deterministic torch kernels (the scripts set
`CUBLAS_WORKSPACE_CONFIG=:4096:8` when it is not already set).

## Tests

```bash
python -m unittest discover -s tests -v      # unit tests (seconds) and end-to-end pipeline tests (a few minutes)
```

The pipeline tests run, for both example systems: offline collection, offline training, online training on CPU (and
GPU when available), and evaluation of rules and trained checkpoints.

## Citation

Yeganeh, Y., Shekari, M., Frigerio, N., Pagano, D., & Matta, A. (2026). *Event-Driven Reinforcement Learning Enables Long-Horizon Control in Semiconductor Fabrication*. *arXiv preprint arXiv:2606.10705*.

```
@article{yeganeh2026event,
  title={Event-Driven Reinforcement Learning Enables Long-Horizon Control in Semiconductor Fabrication},
  author={Yeganeh, Yavar and Shekari, Mahsa and Frigerio, Nicla and Pagano, Daniele and Matta, Andrea},
  journal={arXiv preprint arXiv:2606.10705},
  year={2026},
  url={https://arxiv.org/abs/2606.10705}
}
```

## Contributing

Contributions are welcome: bug fixes, new agents and algorithms, new example systems, documentation. Please open an
issue for bugs and questions. Keep the repository generic: do not add proprietary data, private simulator details,
confidential scenario identifiers or application-specific schemas.
