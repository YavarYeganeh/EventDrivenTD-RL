from __future__ import annotations

import argparse
import shlex
import time

from sim.commands import CMD_INITIALIZE, CMD_RUN_STEP, CMD_WAITING, CMD_STOP
from sim.config import SimulationConfig
from sim.interfaces import EventDrivenSystem
from sim.loader import load_system


def run_evaluation(system: EventDrivenSystem) -> None:
    config = system.config

    if config.warmup_time > 0:
        system.run_until(config.warmup_time)

    system.enable_policy_initialization()

    if config.load_policy:
        system.request_policy_sync()

    system.run_until(system.now() + config.horizon_time)


def initialize_training(system: EventDrivenSystem) -> None:
    config = system.config

    if config.warmup_time > 0:
        system.run_until(config.warmup_time)

    system.enable_policy_initialization()

    if config.load_policy:
        system.request_policy_sync()

    if config.prefill_time > 0:
        system.run_until(system.now() + config.prefill_time)

    system.control.set_command(CMD_WAITING)
    print(
        f"Simulation worker: scenario={config.scenario_id} "
        "initialization completed. Waiting for next command."
    )


def run_training_step(system: EventDrivenSystem) -> None:
    config = system.config
    start_position = system.control.get_position()
    count = getattr(system, "completed_count", None)  # optional: exact count of completed experiences
    start_completed = count() if count else 0
    empty_intervals = 0

    # run at least one interval, then continue until a new completed experience exists
    # (same do-while semantics as the original worker loop)
    while True:
        system.run_until(system.now() + config.step_time)
        empty_intervals += 1

        if (count() > start_completed) if count else system.experiences.has_completed_experience(start_position):
            break

        if empty_intervals > config.max_empty_intervals:
            print(
                "Warning: no completed experience after "
                f"{config.max_empty_intervals} simulation intervals."
            )
            break

    system.request_policy_sync()
    system.control.set_command(CMD_WAITING)


def run_training_loop(system: EventDrivenSystem) -> None:
    try:
        while True:
            command = system.control.get_command()

            if command == CMD_INITIALIZE:
                initialize_training(system)
            elif command == CMD_RUN_STEP:
                run_training_step(system)
            elif command == CMD_STOP:
                print(
                    "Controller requested simulation shutdown: "
                    f"scenario={system.config.scenario_id}"
                )
                break

            time.sleep(system.config.command_poll_seconds)
    finally:
        system.experiences.close()
        system.control.close()
        system.close()


def build_config_from_args(args: argparse.Namespace) -> SimulationConfig:
    return SimulationConfig(
        training_mode=bool(args.train),
        warmup_time=float(args.warmup_time),
        prefill_time=float(args.prefill_time),
        horizon_time=float(args.horizon_time),
        step_time=float(args.sim_interval_time),
        command_poll_seconds=float(args.cmd_wait),
        scenario_id=args.scenario_id,
        random_seed=args.seed,
        load_policy=bool(args.load_agent),
        policy_path=args.load_path or "",
        max_empty_intervals=int(args.max_empty_intervals),
        results_dir=args.train_results_dir or "",
        tensor_dir=args.mm_dir or "",
    )


def make_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--system",
        default="examples.synthetic_fab",
        help=(
            "System adapter: a module exposing get_spec()/SPEC and build_system(), "
            "e.g. 'examples.synthetic_fab' or 'examples.healthcare_cas'."
        ),
    )
    parser.add_argument("--system_args", default="", help="Extra arguments for the system adapter, e.g. \"--preset large\".")

    # Arguments passed by train_online.py / evaluate.py.
    parser.add_argument("--scenario_id", "-id", default=0)
    parser.add_argument("--train", action="store_true")
    parser.add_argument("--agent", default="fifo", help="Policy: random, fifo, spt or an RL agent (dql, sac, ppo, ppo_q, ppo_q_v, cql_q, cql_ac, iql).")
    parser.add_argument("--warmup_agent", default="fifo", help="Rule used before the policy is enabled (warm-up and replay prefill).")
    parser.add_argument("--load_agent", action="store_true")
    parser.add_argument("--load_path", default="")
    parser.add_argument("--latent_dim", type=int, default=1024, help="Hidden width of the agent networks (must match the checkpoint).")
    parser.add_argument("--no_constraint_bias", action="store_true", help="Disable the time-window constraint bias of the agents.")
    parser.add_argument("--train_results_dir", default="")
    parser.add_argument("--output_dir", default="", help="Evaluation results directory.")
    parser.add_argument("--precision", default="float32")
    parser.add_argument("--sim_interval_time", type=float, default=60.0)
    parser.add_argument("--cmd_shm", default="")
    parser.add_argument("--rb_shm", default="")
    parser.add_argument("--rb_cap", type=int, default=0)
    parser.add_argument("--mm_dir", default="")
    parser.add_argument("--num_threads", type=int, default=1, help="Torch CPU threads of this worker.")

    # Generic simulation timing.
    parser.add_argument("--warmup_time", "--rand_init_time", type=float, default=960.0, help="Time run with --warmup_agent before the policy is enabled.")
    parser.add_argument("--prefill_time", type=float, default=480.0, help="Training only: time run with the policy to prefill the replay buffer.")
    parser.add_argument("--horizon_time", type=float, default=2400.0, help="Evaluation only: time run with the policy after warm-up.")
    parser.add_argument("--cmd_wait", type=float, default=0.01)
    parser.add_argument("--max_empty_intervals", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=None)

    # Reward weights (event: alpha, beta, zeta; system: gamma, delta, phi).
    parser.add_argument("--r_alpha", type=float, default=1.0)
    parser.add_argument("--r_beta", type=float, default=1.0)
    parser.add_argument("--r_zeta", type=float, default=1.0)
    parser.add_argument("--r_gamma", type=float, default=1.0)
    parser.add_argument("--r_delta", type=float, default=1.0)
    parser.add_argument("--r_phi", type=float, default=1.0)
    parser.add_argument("--no_constraint_term", action="store_true")
    parser.add_argument("--skip_r_system", action="store_true", help="System reward is computed by the trainer (segment sampler).")

    return parser


def main() -> None:
    parser = make_parser()
    args, unknown_args = parser.parse_known_args()

    # publish the encoding sizes of the system before any RL module is imported
    from framework.system_spec import configure

    system_args = shlex.split(args.system_args or "") + list(unknown_args)
    configure(args.system, system_args)

    config = build_config_from_args(args)
    system = load_system(
        args.system,
        config=config,
        cli_args=args,
        unknown_args=system_args,
    )

    if system.config.training_mode:
        run_training_loop(system)
    else:
        try:
            run_evaluation(system)
        finally:
            system.close()  # writes the evaluation results


if __name__ == "__main__":
    main()
