"""
Online training: the trainer (this process, GPU or CPU) and one simulation worker per scenario (CPU processes,
``simulate.py``) exchange experiences through shared memory.

Commands (trainer <-> simulation worker):
    {
        0: Trainer → Sim = Initialize: warm up with the warm-up rule, enable the policy, prefill the replay buffer
        1: Trainer → Sim = Run for INTERVAL_TIME with the policy to obtain at least one new experience, then the trainer updates the policy and requires policy synchronization
        2: Sim → Trainer = Task completed, waiting for the next command
       -1: Trainer → Sim = Finish the simulation and close
    }

Example:
    python train_online.py --system examples.synthetic_fab --system_args "--preset small" --algorithm sac \\
        --train_scenarios 0 1 2 3 --sim_duration 4800
"""

import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")  # required by torch.use_deterministic_algorithms on CUDA
import copy
import importlib
import json
import os
import shlex
import sys
import shutil
import torch
import argparse
from datetime import datetime
import numpy as np
from multiprocessing import shared_memory
import subprocess


ROOT = os.path.dirname(os.path.abspath(__file__))


""" Default Settings """

default_scenarios = list(range(8))


""" Option Settings """

parser = argparse.ArgumentParser()

# system settings
parser.add_argument('--system', type=str, default='examples.synthetic_fab', help="System adapter module, e.g. examples.synthetic_fab or examples.healthcare_cas")
parser.add_argument('--system_args', type=str, default='', help='Arguments of the system adapter, e.g. "--preset large"')
parser.add_argument('--reward_norm', type=str, default='', help="Reward normalization JSON (default: the file declared by the system, if any)")
parser.add_argument('--warmup_time', type=float, default=960, help="Simulated time run with --warmup_agent before the policy is enabled")
parser.add_argument('--warmup_agent', type=str, default='fifo', help="Rule used during the warm-up")
parser.add_argument('--prefill_time', type=float, default=None, help="Simulated time run with the policy to prefill the replay buffer (default: segment_length + 2 * sim_interval_time)")
parser.add_argument('--device', type=str, default=None, help="cuda, cuda:1, cpu (default: cuda if available)")
parser.add_argument('--results_root', type=str, default='./results/online_training/')

# training settings
parser.add_argument('--algorithm', type=str, default='dql', help="Online RL algorithm: dql, sac, ppo (= ppo_q), ppo_q_v")
parser.add_argument('--seed', type=int, default=0)
parser.add_argument('--train_scenarios', type=int, nargs='+', default=default_scenarios) # list of scenario ids to train on
parser.add_argument('--use_pretrained', action='store_true', help="To use a pretrained agent model to continue training.")
parser.add_argument('--reset_q_head', action='store_true', help="To reset the Q-head when using a pretrained agent model. If not set, the full model is loaded.")
parser.add_argument('--freeze_q_backbone', action='store_true', help="To freeze the Q-backbone when using a pretrained agent model.")
parser.add_argument('--unfreeze_iteration', type=int, default=100, help="The iteration to unfreeze the Q-backbone if --freeze_q_backbone is set.")
parser.add_argument('--load_path',
                    type=str,
                    default='',
                    help="Path to the checkpoint to load the agent from")
parser.add_argument('--ignore_sim_duration', action='store_true', help="Ignore --sim_duration and use --num_iterations.")
parser.add_argument('--sim_duration', type=float, default=480*90, help="Simulated time of training interaction per scenario (num_iterations = sim_duration // sim_interval_time)")
parser.add_argument('--num_iterations', type=int, default=15_000) # training iteration; not gradient iteration
parser.add_argument('--gamma', type=float, default=0.99)
parser.add_argument('--rb_cap', type=int, default=50_000) # replay buffer capacity per scenario
parser.add_argument('--latent_dim', type=int, default=1024)
parser.add_argument('--dropout', type=float, default=0.1)
parser.add_argument('--grad_clip_maxnorm', type=float, default=5.0)
parser.add_argument('--save_interval', type=int, default=500)
parser.add_argument('--valid_interval', type=int, default=500)
parser.add_argument("--sim_interval_time", type=int, help="Interval time to run sim to obtain new experiences", default=60) # 60 mins is faster
parser.add_argument(
    '--precision',
    type=str,
    default='float32',
    choices=['float32', 'float64', 'float16', 'bfloat16'],
    help="Floating point precision to use (bfloat16 is only for torch)"
)

# sampler and td settings
parser.add_argument('--sampler', type=str, default='segment', choices=['latest', 'segment'], help="Sampler type to obtain training data")
parser.add_argument('--num_scenario_subsampling', type=int, default=4,
                    help="Number of scenario subsampling steps (going over all) for gradient steps.") # paying attention to gpu memory usage
parser.add_argument('--td_agg', type=str, default='mean', choices=['mean', 'weighted', 'event', 'time_weighted', 'segment_weighted'],
                    help="TD aggregation: mean (Eq. 12) or weighted (duration weights, see --weighted_by). Legacy aliases: event = mean; time_weighted = weighted --weighted_by event; segment_weighted = weighted --weighted_by segment.")
parser.add_argument('--weighted_by', type=str, default='segment', choices=['segment', 'event'],
                    help="Only with --td_agg weighted. segment: durations inside the sampled segment (Eq. 14, needs --sampler segment); event: durations inside the latest parent event (Eq. 13, needs --sampler latest).")
parser.add_argument('--parent_threshold', type=float, default=120, help="This threshold is used to find the last valid parent experience for training from the replay buffer. Only with weighting by event (Eq. 13).")
parser.add_argument('--segment_length', type=float, default=480, help="This is the length of each segment used for aggregation of events for training from the replay buffer.") # shorter segments propagate the system reward faster
parser.add_argument('--replay', type=int, default=3, help="More than one is how many times sampling from replay buffer. (off-policy)")
parser.add_argument('--grad_steps', type=int, default=1, help="Number of gradient updates per sampled data")

# explore parameters
parser.add_argument("--explore_start", type=float, default=1.0)
parser.add_argument("--explore_end", type=float, default=1.0)
parser.add_argument("--explore_max_it_ratio", type=float, default=0.5)
parser.add_argument("--explore_mode", type=str, default="cosine", choices=["cosine", "linear", "exp"])

# reward aggregation parameters
parser.add_argument('--no_constraint_term', action='store_true', help="To remove the time-window constraint term in reward aggregation.")
parser.add_argument('--r_alpha', type=float, default=0) # removing shaping elements 
parser.add_argument('--r_beta', type=float, default=0) # removing shaping elements 
parser.add_argument('--r_zeta', type=float, default=1)
parser.add_argument('--r_gamma', type=float, default=1)
parser.add_argument('--r_delta', type=float, default=1)
parser.add_argument('--r_phi', type=float, default=0) # removing number of move outs

# shared settings
parser.add_argument('--lr', type=float, default=5e-5)
parser.add_argument('--lr_actor', type=float, default=5e-5)
parser.add_argument('--lr_critic', type=float, default=None)
parser.add_argument('--target_tau', type=float, default=0.005)
parser.add_argument('--target_sync_every', type=int, default=500)

# PPO-style hyperparameters
parser.add_argument('--ppo_clip_eps', type=float, default=0.2)
parser.add_argument('--ppo_clip_log_ratio', type=float, default=7) # clips ratio to ~1000 to prevent loss exploding
parser.add_argument('--ppo_entropy_coef', type=float, default=0.01) 
parser.add_argument('--ppo_adv_clip', type=float, default=-1) # negative means no clipping; positive means clip advantage to [-ppo_adv_clip, ppo_adv_clip]

# sac hyperparameters
parser.add_argument('--no_auto_alpha', action='store_true')
parser.add_argument('--alpha_init', type=float, default=0.1)
parser.add_argument('--policy_init_temperature', type=float, default=None, help="Scale policy logits copied from q_net1 by 1/T (e.g. alpha_init); None = current behavior")
parser.add_argument('--ppo_adv', type=str, default='qbaseline', choices=['qbaseline', 'eq19', 'gae'], help="PPO advantage: twin-Q state baseline (default), legacy Eq. 19 (group-relative), or gae = PPO with a V critic and GAE (baseline, framework/algorithms/online/ppo_gae.py)")
parser.add_argument('--gae_lambda', type=float, default=0.95, help="PPO-GAE: lambda of GAE(gamma, lambda)")
parser.add_argument('--ppo_target_kl', type=float, default=0.05, help="PPO: skip actor updates when approx KL(behavior || current) on the batch exceeds this; 0 disables")
parser.add_argument('--lr_alpha', type=float, default=None)
parser.add_argument('--target_entropy', type=float, default=None)
parser.add_argument('--target_entropy_multiplier', type=float, default=0.98) # 0.98 keep it close to the uniform while 0.5 incentivize sparse policy and search: sqrt(|A|))

# credit-assignment baselines (isolation of the TD aggregation layer; SAC only; see framework/reward_redistribution.py)
parser.add_argument('--credit', type=str, default='td_agg', choices=['td_agg', 'rd', 'rudder', 'seq'],
                    help="td_agg = our aggregated TD (unchanged sac.py); rd = return decomposition (RRD with K=N); rudder = RUDDER redistribution; seq = truncated discounted-sequence TD, feedback only at the last event")
parser.add_argument('--rd_K', type=int, default=0, help="rd: events subsampled per group; 0 = full group (RRD with K=N); 64 = RRD default")
parser.add_argument('--lr_credit', type=float, default=None, help="Learning rate of the reward model (rd, rudder); None = critic learning rate")
parser.add_argument('--rudder_hidden', type=int, default=256)
parser.add_argument('--rudder_aux', type=float, default=0.5, help="rudder: weight of the continuous return-prediction auxiliary loss")
parser.add_argument('--credit_weight_floor', type=float, default=0.1, help="rudder: w_e floored at floor/N when converting contributions to per-event credit (weighted only)")
parser.add_argument('--seq_n', type=int, default=0, help="seq: n-step horizon; 0 = to the segment end")
parser.add_argument('--seq_gamma', type=float, default=None, help="seq and PPO-GAE: per-event discount along the ordered group; None = --gamma")
parser.add_argument('--seq_terminal', type=str, default='sum', choices=['sum', 'raw'], help="seq and PPO-GAE: last-event feedback N*r_g (sum) or r_g (raw)")

args = parser.parse_args()

if args.prefill_time is None:
    args.prefill_time = args.segment_length + 2 * args.sim_interval_time


""" System: publish its encoding sizes before the RL core is imported """

from framework.system_spec import configure

system_args = shlex.split(args.system_args)
system_spec = configure(args.system, system_args)
if args.reward_norm:
    os.environ["EDRL_REWARD_NORM"] = os.path.abspath(args.reward_norm)
elif os.environ.get("EDRL_REWARD_NORM"):
    os.environ["EDRL_REWARD_NORM"] = os.path.abspath(os.environ["EDRL_REWARD_NORM"])
print(f"System: {system_spec.get('name', args.system)} | spec: {system_spec}")

from framework.utils import (
    Logger,
    run_envs,
    set_seed,
    ExploreScheduler,
    split_into_subspaces,
)
from framework.replay_buffer import cmd_dtype, experience_dtype
from framework.reward import Segment_Aggregator

if args.credit != 'td_agg':
    assert args.algorithm == 'sac', "The credit baselines (--credit rd/rudder/seq) are implemented for --algorithm sac."
if args.ppo_adv == 'gae':
    assert args.algorithm in ('ppo', 'ppo_q'), "PPO-GAE (--ppo_adv gae) is selected with --algorithm ppo (or ppo_q)."

# internal aggregation modes; results folders keep these names (tdevent, tdtime_weighted, tdsegment_weighted)
if args.td_agg in ("mean", "event"):
    args.td_agg, args.weighted_by = "event", None  # Eq. 12 (weighted_by unused)
elif args.td_agg == "weighted":
    args.td_agg = "segment_weighted" if args.weighted_by == "segment" else "time_weighted"  # Eq. 14 or Eq. 13
elif args.td_agg == "time_weighted":
    args.weighted_by = "event"  # legacy alias of weighted --weighted_by event (Eq. 13)
elif args.td_agg == "segment_weighted":
    args.weighted_by = "segment"  # legacy alias of weighted --weighted_by segment (Eq. 14)

constraint_term = not args.no_constraint_term
print(f"Using time-window constraint term: {constraint_term} in reward aggregation!")

device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
print(f"Training device: {device}")

precision = args.precision  # fp32 is faster / safer than fp64 (but less accurate)
# set torch precision
if precision == "float64":
    dtype = torch.float64
elif precision == "float16":
    dtype = torch.float16
elif precision == "bfloat16":
    dtype = torch.bfloat16
else:
    dtype = torch.float32


""" Results Directory """

timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')

# signature
values = [

    # algorithm
    args.algorithm,

    # initialization / training mode
    f"pre{int(args.use_pretrained)}",
    f"rq{int(args.reset_q_head)}",

    # core experiment identity
    f"s{args.seed}",
    f"sub{args.num_scenario_subsampling}",
    f"rep{args.replay}",
    f"gs{args.grad_steps}",

    # RL setup
    f"td{args.td_agg}",
    f"seg{args.segment_length}",
    f"samp{args.sampler}",
    f"g{args.gamma}",

    # optimization
    f"lr{args.lr}",

    # model size
    f"h{args.latent_dim}",

    # reward aggregation
    f"ra{args.r_alpha}",
    f"rb{args.r_beta}",
    f"rz{args.r_zeta}",
    f"rg{args.r_gamma}",
    f"rd{args.r_delta}",
    f"rp{args.r_phi}",
]

if args.credit != 'td_agg':  # appended only for the baselines, so existing run names are unchanged
    values.append(f"cr{args.credit}")
    if args.credit == 'rd':
        values.append(f"K{args.rd_K}")
    if args.credit == 'seq':
        values += [f"n{args.seq_n}", f"term{args.seq_terminal}"]
if args.ppo_adv == 'gae' and args.algorithm in ('ppo', 'ppo_q'):
    values += ["advgae", f"lam{args.gae_lambda}", f"term{args.seq_terminal}"]

suffix = '_'.join(map(str, values))
suffix = suffix.replace('.', '-')

results_dir = os.path.abspath(os.path.join(args.results_root, timestamp, suffix))
checkpoint_dir = os.path.join(results_dir, "checkpoints/")
mm_dir = os.path.join(results_dir, "mm_tensors/")
checkpoint_path = os.path.join(checkpoint_dir, "agent.pt")

os.makedirs(checkpoint_dir, exist_ok=True)
with open(os.path.join(results_dir, "args.json"), "w") as f: json.dump({**vars(args), "system_spec": system_spec}, f, indent=1)

""" CSV for recording training statistics (e.g., loss, rewards)"""

stats_path = os.path.join(results_dir, "train_stats.csv")


""" Reproducibility
    (Environment variable for reproducibility: $ export CUBLAS_WORKSPACE_CONFIG=:4096:8)
"""

torch.use_deterministic_algorithms(True)
set_seed(args.seed)


""" Logging """

sys.stdout = Logger(f'{results_dir}/output_log.txt')


""" Algorithm Instantiation (includes agent, optimizers, and trainer) """

if args.credit != 'td_agg':
    algorithm_file = 'sac_rr'   # SAC baselines: same SAC, redistributed-credit critic
elif args.ppo_adv == 'gae' and args.algorithm in ('ppo', 'ppo_q'):
    algorithm_file = 'ppo_gae'  # PPO baseline: V critic + GAE; the sims keep the 'ppo' agent
else:
    algorithm_file = 'ppo_q' if args.algorithm == 'ppo' else args.algorithm  # ppo = ppo_q (the duplicate ppo.py was removed); names and folders keep 'ppo'
algorithm_module = importlib.import_module(f"framework.algorithms.online.{algorithm_file}")
algorithm = algorithm_module.Algorithm(args, device, dtype, stats_path)

if args.algorithm in {'ppo', 'ppo_q', 'ppo_q_v'}:
    on_policy = True
else:
    on_policy = False

if args.algorithm in {'ppo', 'ppo_q', 'ppo_q_v', 'sac'}:
    with_candidate_info = True
else:
    with_candidate_info = False


""" Number of Iterations """

if args.ignore_sim_duration:
    num_iterations = args.num_iterations
else:
    num_iterations = int(args.sim_duration // args.sim_interval_time)
num_gradients = args.grad_steps * args.replay * num_iterations * min(args.num_scenario_subsampling, len(args.train_scenarios))
print(
    f"Constrain sim duration to {args.sim_duration}: {not args.ignore_sim_duration} | "
    f"Num iterations: {num_iterations} | "
    f"Num gradient steps: {num_gradients}"
)


""" Exploration Instantiation """

max_explore_grad_it = int(num_gradients * args.explore_max_it_ratio)
explore = ExploreScheduler(
    explore_start = args.explore_start,
    explore_end   = args.explore_end,
    max_explore_it = max_explore_grad_it,
    mode = args.explore_mode
)
future_explore_value = explore(it=1)


""" Simulation Agent Instantiation """

if args.use_pretrained:
    
    assert os.path.isfile(args.load_path), f"Checkpoint file {args.load_path} not found!"
    
    algorithm.agent.load_chpt(args.load_path)
    if args.policy_init_temperature:  # policy initialized from q_net1 -> softmax(Q / T)
        with torch.no_grad():
            algorithm.agent.policy_net[-1].weight.div_(args.policy_init_temperature)
            algorithm.agent.policy_net[-1].bias.div_(args.policy_init_temperature)
        print(f"Policy logits scaled by 1/{args.policy_init_temperature} (temperature-consistent init).")
    print(f"Copied checkpoint from {args.load_path}, to be trained and maintained at {checkpoint_path}.")

    if args.reset_q_head:
        algorithm.agent.reset_q_head()
        print(f"Q-head reset after loading pretrained model.")

    if args.algorithm in ["dql", "wtd"]:
        algorithm.agent.update_target_network()
        print(f"Target network synced.")
    else: 
        algorithm.target_agent = copy.deepcopy(algorithm.agent).to(device)
        algorithm.target_agent.eval()
        for p in algorithm.target_agent.parameters():
            p.requires_grad_(False)

    if args.freeze_q_backbone:
        algorithm.agent.freeze_q_backbone()
        print(f"Q-backbone frozen for the first {args.unfreeze_iteration} iterations.")

    if args.policy_init_temperature:  # simulators must load the scaled policy, not the raw checkpoint
        algorithm.agent.save_chpt(checkpoint_path, future_explore_value=future_explore_value)
    else:
        shutil.copy(args.load_path, checkpoint_path) # since the current approach is (generally) off-policy the replay buffer pre-fill can be with full chpt (incl. Q-head)

else:

    algorithm.agent.save_chpt(checkpoint_path, future_explore_value=future_explore_value) # save initial model
    print(f"Copied checkpoint into {checkpoint_path}, to be trained and maintained there.")


""" TD Method """

print("Warning: The length of window in the simulations should be appropriate with the TD aggregation method.")

if args.td_agg == "time_weighted":
    assert args.sampler == "latest", "Weighting by event (Eq. 13) needs the latest_experiences sampler. Please set --sampler to 'latest'."
    assert args.algorithm in ("dql", "sac", "ppo", "ppo_q", "ppo_q_v"), "The duration-weighted aggregation (Eq. 13) is implemented for the online algorithms dql, sac, ppo, ppo_q, ppo_q_v."

elif args.td_agg == "segment_weighted":
    assert args.sampler == "segment", "Weighting by segment (Eq. 14) needs the segment_experiences sampler. Please set --sampler to 'segment'."
    assert args.algorithm in ("dql", "sac", "ppo", "ppo_q", "ppo_q_v"), "The duration-weighted aggregation (Eq. 14) is implemented for the online algorithms dql, sac, ppo, ppo_q, ppo_q_v."

elif args.td_agg == "event":
    assert args.sampler == "segment", "The TD event-based aggregation is needs the segment_experiences sampler. Please set --sampler to 'segment'."

else:
    raise ValueError(f"Unsupported TD aggregation method: {args.td_agg}")
    

""" Sampler Instantiation """

if args.sampler == "latest":
    print("Using latest_experiences sampler to obtain training data from the replay buffer.")
    from framework.weighted_aggregation import latest_experiences_full  # same groups/weights as sampler.latest_experiences (unchanged), plus candidate info
    sampler = latest_experiences_full

elif args.sampler == "segment":
    print("Using segment_experiences sampler to obtain training data from the replay buffer.")
    from framework.sampler import segment_experiences
    sampler = segment_experiences
    segment_reward = Segment_Aggregator(gamma=args.r_gamma, delta=args.r_delta, phi=args.r_phi)

needs_order = args.credit in ('rudder', 'seq') or algorithm_file == 'ppo_gae'
if needs_order:  # same samplers, plus each group's chronological event order (framework/event_order.py)
    from framework.event_order import segment_experiences_ordered, latest_experiences_full_ordered
    sampler = latest_experiences_full_ordered if args.sampler == "latest" else segment_experiences_ordered


""" Simulation scenarios instantiation """

proc = {}

shm_cmd = {}
shm_cmd_size = int(3*cmd_dtype.itemsize) # 3 times the capacity to avoid overflow
cmd = {}

shm_rb = {}
shm_rb_size = int(1.5*args.rb_cap*experience_dtype.itemsize) # 1.5 times the capacity to avoid overflow
rb = {}

shm_prefix = f"edrl{os.getpid() % 100000}{os.urandom(3).hex()}"  # short names (macOS limits shared-memory names to 31 chars)

for i in args.train_scenarios:

    shm_cmd[i] = shared_memory.SharedMemory(create=True, size=shm_cmd_size, name= shm_prefix + "_cmd_" + str(i)) 
    cmd[i] = np.ndarray((1,), dtype= cmd_dtype, buffer=shm_cmd[i].buf)
    cmd[i]["cmd"] = 0 # init command to 0 # will int sims
    cmd[i]["position"] = 0 # init position in the replay buffer
    
    shm_rb[i] = shared_memory.SharedMemory(create=True, size=shm_rb_size, name= shm_prefix + "_rb_" + str(i)) 
    rb[i] = np.ndarray((args.rb_cap,), dtype=experience_dtype, buffer=shm_rb[i].buf)
    rb[i]["active"] = False # init all slots to inactive

    argv = [
        sys.executable, os.path.join(ROOT, "simulate.py"),
        "--system", args.system,
        f"--system_args={args.system_args}",  # "=" form: the value starts with "--"
        "--scenario_id", str(i),
        "--seed", str(args.seed),
        "--warmup_time", str(args.warmup_time),
        "--warmup_agent", str(args.warmup_agent),
        "--prefill_time", str(args.prefill_time),
        "--latent_dim", str(args.latent_dim),
        "--train",
        "--agent", str(args.algorithm),
        "--load_agent",
        "--load_path", str(checkpoint_path),
        "--train_results_dir", results_dir, 
        "--precision", precision,
        "--sim_interval_time", str(args.sim_interval_time),
        "--cmd_shm", str(shm_cmd[i].name),
        "--rb_shm", str(shm_rb[i].name),
        "--rb_cap", str(args.rb_cap),
        "--r_alpha", str(args.r_alpha),
        "--r_beta", str(args.r_beta),
        "--r_zeta", str(args.r_zeta),
        "--r_gamma", str(args.r_gamma),
        "--r_delta", str(args.r_delta),
        "--r_phi", str(args.r_phi),
        "--mm_dir", str(mm_dir),
    ]
    
    if args.no_constraint_term:
        argv.append("--no_constraint_term")

    if args.sampler == "segment": # for faster sim
        argv.append("--skip_r_system")

    proc[i] = subprocess.Popen(argv, cwd=ROOT)    
    
    print(f"Started simulation process for scenario {i}, with PID {proc[i].pid}") 

 
""" Training Loop """

def save_periodic_checkpoint(grad_it, stats):
    # checkpoint after exactly (grad_it - 1) gradient steps; ckpt_{grad_it}.pt keeps the previous naming (e.g. ckpt_10001 = 10,000 steps)
    elapsed_time = (datetime.now() - start_time).total_seconds() / 60  # in minutes
    torch.save({
        "algorithm": args.algorithm,
        "iteration": grad_it,
        "model_state_dict": algorithm.agent.state_dict(),
        "optimizer_state_dict": algorithm.optimizer.state_dict() if hasattr(algorithm, 'optimizer') else None,
        "loss": stats['loss'],
        "training_time_min": round(elapsed_time, 3),
        "precision": str(precision),
        **({"credit": args.credit, "credit_model_state_dict": algorithm.credit_state_dict()} if args.credit != 'td_agg' else {}),
    }, os.path.join(checkpoint_dir, f"ckpt_{grad_it}.pt"))
    print(f"[Iter {grad_it}] checkpoint saved (loss={stats['loss']:.4g})")


def shutdown_simulations():

    # signal to have the sims closed
    for i in args.train_scenarios:

        cmd[i]["cmd"] = -1

    for i in args.train_scenarios:
        try:
            proc[i].wait(timeout=60)
        except subprocess.TimeoutExpired:
            proc[i].kill()

    # close the shared memory in the main process
    for i in args.train_scenarios:
        for shm in (shm_cmd[i], shm_rb[i]):
            shm.close()
            try:
                shm.unlink()
            except FileNotFoundError:
                pass


start_time = datetime.now()
grad_it = 1 # number of gradient steps is different than training iteration, which is interacting with the environment obtaining new data
stats = {"loss": float("nan")}
try:
  for train_it in range(1, num_iterations + 1):

    # ---- running all environments to obtain new experiences and data for policy update ----------
    run_envs(cmd, procs=proc)

    """ Start of the gradient sub-loops """

    #---- randomly split scenarios into subspaces ----------
    subspaces = split_into_subspaces(scenarios=args.train_scenarios, num_subspaces=args.num_scenario_subsampling) 
    
    for scenario_list in subspaces:

        for i in range(args.replay):
 
            # ----------------  latest vs replay  -------------------
            if i==0:
                latest = True
            else:
                latest = False # -> sample replay (except for time_weighted, which resample latest)

            # ----------------  TD method  -------------------
            if args.td_agg == "time_weighted":

                # ---- obtaining training data experiences ----------
                with torch.no_grad():
                    data = sampler(rb, cmd, gamma=args.gamma, scenario_list=scenario_list, threshold=args.parent_threshold, with_candidate_info=with_candidate_info)
                event_order = None
                if needs_order:
                    data, event_order = data

                # ------- unpack ---------
                s_a_0, log_prob_0, s_a_0_all, s_a_1, r_event, r_group, reward_elements, group_sizes, s0_sizes, s0_all_sizes, s1_sizes, weights, agg_weights = data

                # ---- move (single .to call avoids extra GPU copy) ----------
                s_a_0 = s_a_0.to(device=device, dtype=dtype, non_blocking=True)
                s_a_1 = s_a_1.to(device=device, dtype=dtype, non_blocking=True)
                r_event = r_event.to(device=device, dtype=dtype, non_blocking=True)
                r_group = r_group.to(device=device, dtype=dtype, non_blocking=True)
                weights = weights.to(device=device, dtype=dtype, non_blocking=True) # gamma here
                agg_weights = agg_weights.to(device=device, dtype=dtype, non_blocking=True) # duration weights (Eq. 13)
                rewards = r_event + r_group # total rewards for stats
                if with_candidate_info:
                    log_prob_0 = log_prob_0.to(device=device, dtype=dtype, non_blocking=True)
                    s_a_0_all = s_a_0_all.to(device=device, dtype=dtype, non_blocking=True)

                # ----------------  data tuple for training step  -------------------
                data = (s_a_0, log_prob_0, s_a_0_all, s_a_1, r_event, r_group, group_sizes, s0_sizes, s0_all_sizes, s1_sizes, weights)

            # ----------------  TD method  -------------------
            elif args.td_agg in ("event", "segment_weighted"):

                seg_weighted = args.td_agg == "segment_weighted"  # Eq. 14: same segment group, reward and latest/replay sampling as Eq. 12; only the weights differ

                # ---- obtaining training data experiences ----------
                with torch.no_grad():
                    if seg_weighted:
                        data = sampler(rb, segment_reward=segment_reward, scenario_list=scenario_list, length=args.segment_length, gamma=args.gamma, latest=latest, with_candidate_info=with_candidate_info, with_agg_weights=True)
                    else:
                        data = sampler(rb, segment_reward=segment_reward, scenario_list=scenario_list, length=args.segment_length, gamma=args.gamma, latest=latest, with_candidate_info=with_candidate_info)
                event_order = None
                if needs_order:
                    data, event_order = data

                # ------- unpack ---------
                if seg_weighted:
                    s_a_0, log_prob_0, s_a_0_all, s_a_1, r_event, r_group, reward_elements, group_sizes, s0_sizes, s0_all_sizes, s1_sizes, weights, agg_weights = data
                else:
                    s_a_0, log_prob_0, s_a_0_all, s_a_1, r_event, r_group, reward_elements, group_sizes, s0_sizes, s0_all_sizes, s1_sizes, weights = data

                # ---- move (single .to call avoids extra GPU copy) ----------
                s_a_0 = s_a_0.to(device=device, dtype=dtype, non_blocking=True)
                s_a_1 = s_a_1.to(device=device, dtype=dtype, non_blocking=True)
                r_event = r_event.to(device=device, dtype=dtype, non_blocking=True)
                r_group = r_group.to(device=device, dtype=dtype, non_blocking=True)
                weights = weights.to(device=device, dtype=dtype, non_blocking=True) # gamma here
                # for reward_elements it's not necessary to be transferred to the gpu as it's only recorded
                rewards = r_event + r_group # total rewards for stats 
                if with_candidate_info:
                    log_prob_0 = log_prob_0.to(device=device, dtype=dtype, non_blocking=True)
                    s_a_0_all = s_a_0_all.to(device=device, dtype=dtype, non_blocking=True)

                # ----------------  data tuple for training step  -------------------
                data = (s_a_0, log_prob_0, s_a_0_all, s_a_1, r_event, r_group, group_sizes, s0_sizes, s0_all_sizes, s1_sizes, weights)      
                if seg_weighted:
                    agg_weights = agg_weights.to(device=device, dtype=dtype, non_blocking=True)  # duration weights inside the segment (Eq. 14)
                else:
                    agg_weights = None  # Eq. 12: plain group mean
            
            # ----------------  TD method  -------------------
            else: 
                raise NotImplementedError("The TD aggregation is unknown.")

            # ----------------  gradient loop -------------------------
            for j in range(args.grad_steps):
        
                # ----------------  train step  -------------------
                if args.credit == 'td_agg' and algorithm_file != 'ppo_gae':
                    stats = algorithm.train_step(data, grad_it, agg_weights=agg_weights)
                else:
                    stats = algorithm.train_step(data, grad_it, agg_weights=agg_weights, event_order=event_order)

                # ----------------  recoding history  -------------------------
                algorithm.record_stats(stats, rewards, reward_elements, grad_it)

                # ----------------  updating grad it  -------------------------
                grad_it +=1

                # ----------------  periodic checkpoint (inside the gradient loop, so e.g. 10,000 steps is saved exactly) -----
                if (grad_it-1) % args.save_interval == 0:
                    save_periodic_checkpoint(grad_it, stats)
            # ----------------  end gradient loop -------------------------

            # ---------------- cleanup (inside replay loop): free this batch BEFORE the next one is moved to GPU ----------------
            del data, s_a_0, s_a_1, r_event, r_group, rewards, weights, log_prob_0, s_a_0_all, agg_weights  # same names in both aggregation paths

            if device.type == "cuda" and grad_it % 5 == 0:
                torch.cuda.empty_cache()

        # ---------------- update exploration value --------------------------
        future_explore_temp = explore(it=grad_it) # it+1 for future

        # ---------------- save the shared checkpoint for the online sims --------------------------
        algorithm.agent.save_chpt(checkpoint_path, future_explore_value=future_explore_temp) 

        # -----------------  checkpointing: now inside the gradient loop (save_periodic_checkpoint)  -------------------------

        # ---------------- unfreeze q-backbone if applicable ----------------
        if args.freeze_q_backbone and grad_it >= args.unfreeze_iteration:
            algorithm.agent.unfreeze_q_backbone()
            args.freeze_q_backbone = False # to avoid repeating unfreezing in the later iterations
            print(f"Q-backbone unfrozen at iteration {grad_it}.")

# ---------------------------------  end of training  --------------------------------
  print("Training finished!")

  # -------- final checkpoint -----------
  elapsed_time = (datetime.now() - start_time).total_seconds() / 60  # in minutes
  torch.save({
      "algorithm": args.algorithm,
      "iteration": grad_it,
      "model_state_dict": algorithm.agent.state_dict(),
      "optimizer_state_dict": algorithm.optimizer.state_dict() if hasattr(algorithm, 'optimizer') else None,
      "loss": stats['loss'],
      "training_time_min": round(elapsed_time, 3),
      "precision": str(precision),
      **({"credit": args.credit, "credit_model_state_dict": algorithm.credit_state_dict()} if args.credit != 'td_agg' else {}),
  }, os.path.join(checkpoint_dir, f"ckpt_final_{grad_it}.pt"))
  print(f"Final checkpoint saved (loss={stats['loss']:.4g})")
  print(f"Total training time: {elapsed_time:.2f} minutes.")

# ---------------------------------  ending simulations  --------------------------------
finally:
  shutdown_simulations()
