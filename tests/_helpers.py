"""
Test helpers. The RL core reads the encoding sizes when ``framework.encoder`` is first imported, so every test
module configures the system it uses before importing the framework, and tests of other systems run in a
subprocess.
"""

import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

SYSTEM = "examples.synthetic_fab"
SYSTEM_ARGS = ["--preset", "small"]


def configure_default():
    from framework.system_spec import configure
    return configure(SYSTEM, SYSTEM_ARGS)


def run_script(args, timeout=900, env_extra=None):
    """Run a repository script in a fresh interpreter; returns (returncode, combined output)."""
    env = dict(os.environ)
    env.pop("EDRL_STATE_ACTION_DIM", None)
    env.pop("EDRL_STATE_DIM", None)
    env.update(env_extra or {})
    env.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    p = subprocess.run([sys.executable] + list(args), cwd=ROOT, env=env, capture_output=True, text=True, timeout=timeout)
    return p.returncode, p.stdout + p.stderr
