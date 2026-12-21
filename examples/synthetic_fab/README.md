# Synthetic Fab Case

A synthetic re-entrant flow line in the style of semiconductor manufacturing, built to run and benchmark
EventDrivenTD-RL. Everything is generated from seeds: it contains no real fab data, tool names or routes.

```bash
--system examples.synthetic_fab --system_args "--preset small|medium|large --structure_seed 0"
```

## What is in the case

- **Re-entrant routes.** Each flow type cycles through layers that revisit a shared set of tool groups.
- **Setups.** About half of the single-flow tool groups need a setup when the family changes. A setup takes 1-2
  times the processing time. Tool groups are sized for a setup-aware schedule, so a policy that ignores setups
  (FIFO, SPT) loses capacity near the bottlenecks, and work in process grows.
- **Time windows with rework.** Steps after batch tools (and a few others) must start within 60-180 time units of
  the previous step. A late start needs rework: the processing takes twice as long.
- **Batch tools and failures.** Batch tools process several flows of one family together, and tools fail at random.
- **Scenarios.** `--scenario_id` changes the demand mix, the load level (85-95% of the setup-aware capacity) and
  all random streams. The structure stays fixed for a given `--preset` and `--structure_seed`.

| preset | tool groups (setup / batch) | flow types | tools | steps per route |
|---|---|---|---|---|
| small | 8 (4 / 1) | 3 | ~40 | ~17 |
| medium | 16 (9 / 2) | 6 | ~90 | ~34 |
| large | 30 (12 / 4) | 12 | ~290 | ~68 |

Each decision (a free tool) sees one row per waiting flow: the shared state, which covers queues, busy and down
tools per group, the WIP mix and flows close to their window, followed by the candidate's features. These are
flow type, route progress, processing time, **setup match**, time-window value, waiting time, priority, remaining
steps, the queue at the next tool group, tool group, batch information and family.

## Performance

SAC trained online on the `small` preset, compared with the dispatching rules on 10 test scenarios (100-109) that
were not used for training. Each run covers 4,800 time units after a 960 warm-up. Values are the mean ± 95%
confidence interval over the test scenarios.

| policy | throughput / 1000 | mean cycle time | p90 cycle time | mean wait | final WIP | setups / 1000 |
|---|---|---|---|---|---|---|
| FIFO | 27.7 ± 0.8 | 1570 ± 170 | 1890 ± 200 | 40.2 ± 14 | 59.1 ± 14 | 166 ± 3 |
| SPT | 25.8 ± 2.0 | 1500 ± 140 | 2160 ± 370 | 41.4 ± 11 | 75.4 ± 21 | 168 ± 7 |
| random | 26.0 ± 1.1 | 1630 ± 220 | 2180 ± 420 | 44.8 ± 18 | 62.9 ± 14 | 158 ± 10 |
| SAC (4,000 gradient steps) | 28.9 ± 0.9 | 1390 ± 150 | 1890 ± 400 | 29.1 ± 13 | **45.8 ± 9** | 159 ± 6 |
| **SAC (8,500 gradient steps)** | **30.2 ± 1.6** | **1340 ± 100** | **1730 ± 190** | **26.5 ± 10** | 48.5 ± 11 | **153 ± 7** |

Compared with the best rule, the policy after 8,500 gradient steps reaches **+9% throughput**, an **11% shorter
mean cycle time** (15% shorter than FIFO), a **34% shorter mean wait** and **18% less WIP**. Time-window
violations stay as rare as with the rules (below 0.1%). The policy also learned to cut setups. The longer training
improves on the shorter one, and a setup-aware schedule leaves more room for improvement.

Training setup: 8 parallel simulation workers (training scenarios 0-7) on CPU, the learner on one GPU, about
40 minutes of wall-clock time. The reward uses the default weights: time-window penalty, Δ completed operations and
Δ(−WIP).

### Reproduce

```bash
# train (checkpoints are written every 500 gradient steps)
python train_online.py --system examples.synthetic_fab --system_args "--preset small" \
    --algorithm sac --train_scenarios 0 1 2 3 4 5 6 7 --sim_duration 28800 \
    --latent_dim 512 --rb_cap 30000 --grad_steps 4

# evaluate a checkpoint against the rules on the test scenarios
python evaluate.py --system examples.synthetic_fab --system_args "--preset small" --latent_dim 512 \
    --policies fifo spt random sac=results/online_training/<timestamp>/<run>/checkpoints/ckpt_8501.pt \
    --scenarios 100 101 102 103 104 105 106 107 108 109
```

The full run continues to about 23,000 gradient steps; the table uses checkpoints 4,001 and 8,501. Evaluating a
given checkpoint is deterministic. Training results vary from run to run, because the simulation workers and the
learner run asynchronously.

## Files

| file | content |
|---|---|
| `structure.py` | seeded generator of tool groups, flow types and routes (`PRESETS`, `SETUP_SHARE`, `REWORK`) |
| `system.py` | SimPy dynamics (arrivals, processing, rework) and the encoding of states and candidates |
| `__init__.py` | `get_spec` (encoding sizes and feature indices) and `build_system` |
| `reward_norm_<preset>.json` | reward normalization, fitted with `tools/fit_reward_norm.py` on scenarios 900-902 |
