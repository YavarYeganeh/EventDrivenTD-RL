"""
Shared utilities of the RL core: seeding, tensor batching, trainer/worker coordination, exploration schedule,
logging.
"""

import os
import random
import sys
import time

import math
import warnings
from typing import Callable, Optional

import numpy as np
import torch

from framework.encoder import batchable_id, batch_max_id, batch_max_scale, d_s



def existing_s_a_0(entity):
    
    try:
        entity._s_a_0
        return True

    except:
        return False


def set_seed(seed):
    os.environ['PYTHONHASHSEED'] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    # for CPU
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True)
    # for cuDNN (GPU)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False # improve unnecessary runtimes if the input is variable


def sa_batchable(s_a):

    """
    Check if the given s_a was meant for a batch resource (several candidates selected at once).
    Uses the optional batch features declared in the system SPEC; without them every decision is single-pick.
    """

    if batchable_id < 0:
        return False, 1

    batchable = s_a[0, batchable_id]
    batchable = batchable.bool()

    if batchable and batch_max_id >= 0:
        bmax = batch_max_scale*s_a[0, batch_max_id]
    else:
        bmax = 1

    return bool(batchable), max(int(round(float(bmax))), 1)


def all_idle_other(cmd_dict) -> bool: 

    for arr in cmd_dict.values():
        v = arr["cmd"][0]
        try:
            v = v.item()
        except AttributeError:
            pass
        if int(v) != 2:
            return False
    return True


def all_idle(cmd):
    # Snapshot values to avoid issues if keys change during iteration
    return all(slot["cmd"].item() == 2 for slot in list(cmd.values()))


def _check_workers(procs):
    if procs:
        for sid, p in procs.items():
            code = p.poll()
            if code is not None:
                raise RuntimeError(f"Simulation worker of scenario {sid} exited with code {code}. See its output above.")


def run_envs(cmd, poll_interval=0.05, timeout=6*3600, procs=None):
   
    """
    cmd: dict-like mapping {id: {"cmd": int, ...}}
    Waits until all workers are idle (cmd==2), sets all to run (1),
    then waits again until all report idle (2).
    procs (optional): {id: subprocess.Popen}; raises if a worker exits instead of waiting forever.
    """

    # phase 1: wait until all are idle (2)
    start = time.time()
    warned = False
    while not all_idle(cmd):
        _check_workers(procs)
        if timeout and (time.time() - start) > timeout and not warned:
            print("Warning [Training] = Waiting more than 6 hours for all workers to reach cmd==2 (pre-run)")   # print once
            warned = True
        time.sleep(poll_interval)

    # trigger running sims: set all to 1
    for slot in cmd.values():
        slot["cmd"] = 1

    # phase 2: wait until all complete (back to 2)
    start = time.time()
    warned = False
    while not all_idle(cmd):
        _check_workers(procs)
        if timeout and (time.time() - start) > timeout and not warned:
            print("Warning [Training] = Waiting more than 6 hours for all workers to reach cmd==2 (post-run)")   # print once
            warned = True
        time.sleep(poll_interval)


class ExploreScheduler:
   
    """
    Generic exploration-value (e.g., temperature) scheduler by absolute iterations:
      - at it = 1:                 explore_start
      - at it >= max_explore_it:   explore_end
      - otherwise: interpolate between explore_start -> explore_end

    mode ∈ {'linear','cosine','exp'} or supply a custom interpolator f(t) in [0,1]→[0,1].
    """
    def __init__(self,
                 explore_start: float = 3.0,
                 explore_end: float = 1.0,
                 max_explore_it: int = 10_000,
                 mode: str = 'cosine',
                 min_value: float = 1e-6,
                 custom_interp: Optional[Callable[[float], float]] = None):
        assert max_explore_it >= 1, "max_explore_it must be >= 1"
        self.explore_start = float(explore_start)
        self.explore_end   = float(explore_end)
        self.max_explore_it = int(max_explore_it)
        self.mode = mode.lower()
        if self.mode not in {'linear', 'cosine', 'exp'} and custom_interp is None:
            raise ValueError("mode must be 'linear', 'cosine', or 'exp' unless custom_interp is provided.")
        self.min_value = float(min_value)
        self.custom_interp = custom_interp
        self._it = 0  # internal counter for step()


    def _interp_value(self, t: float) -> float:
   
        """
            Interpolate between explore_start (t=0) and explore_end (t=1).
            If custom_interp is provided, it should return a weight w in [0,1]
            and we'll compute start + (end - start) * w.
        """
        if self.custom_interp is not None:
            w = float(self.custom_interp(t))
            return self.explore_start + (self.explore_end - self.explore_start) * w

        if self.mode == 'linear':
            w = t
            return self.explore_start + (self.explore_end - self.explore_start) * w
        elif self.mode == 'cosine':
            w = 0.5 * (1.0 - math.cos(math.pi * t))  # smooth start/finish
            return self.explore_start + (self.explore_end - self.explore_start) * w
        else:  # 'exp' geometric interpolation
            s = max(self.explore_start, self.min_value)
            e = max(self.explore_end,   self.min_value)
            return math.exp((1 - t) * math.log(s) + t * math.log(e))

    def at(self, it: int) -> float:

        """Exploration value at absolute iteration number (1-based)."""
       
        i = max(1, int(it))
        if i >= self.max_explore_it:
            return max(self.explore_end, self.min_value)
        # progress t: 0 at it=1, 1 at it=max_explore_it
        denom = max(1, self.max_explore_it - 1)
        t = (i - 1) / denom
        v = self._interp_value(t)
        return max(float(v), self.min_value)

    __call__ = at  # for sched(it)

    def step(self, k: int = 1) -> float:

        """advancing internal iteration counter and return exploration value."""
        
        self._it = max(1, self._it + int(k))
        return self.at(self._it)

    @property
    def current_it(self) -> int:
        return max(1, self._it)

    def reset(self, it: int = 1) -> None:
        self._it = max(1, int(it))


def split_into_subspaces(scenarios, num_subspaces):

    scenarios = list(scenarios)  # make a copy (list is mutable!)
    random.shuffle(scenarios)

    L = len(scenarios)
    num_subspaces = max(min(int(num_subspaces), L), 1)  # no empty subspaces
    base = L // num_subspaces
    extra = L % num_subspaces

    subspaces = []
    idx = 0
    for i in range(num_subspaces):
        size = base + (1 if i < extra else 0)
        subspaces.append(scenarios[idx : idx + size])
        idx += size

    return subspaces


class Logger(object):
    def __init__(self, filename="training_log.txt"):
        self.console = sys.stdout
        self.file = open(filename, "w")
    
    def write(self, message):
        self.console.write(message)  # Print to console
        self.file.write(message)    # Write to file
        if "\n" in message:        # keep the log file current during long runs
            self.file.flush()
    
    def flush(self):
        self.console.flush()
        self.file.flush()


def find_selected_ids_s_a(s_a_0_all, s_a_0, atol=1e-8):

    eq = torch.isclose(
        s_a_0[:, d_s:].unsqueeze(1),
        s_a_0_all[:, d_s:].unsqueeze(0),
        atol=atol
    ).all(dim=2)

    # safety check
    if not eq.any(dim=1).all():
        warnings.warn("Some rows in s_a_0 not found in s_a_0_all")

    idx = eq.float().argmax(dim=1)

    return idx
