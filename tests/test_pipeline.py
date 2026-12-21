"""
End-to-end tests of the user-facing scripts (each in a fresh process): evaluation, offline collection and training,
online training (CPU, and GPU when available) and evaluation of the trained checkpoints, for both example systems.

    python -m unittest tests.test_pipeline -v        (a few minutes)
"""

import glob
import json
import os
import tempfile
import unittest

import torch

from _helpers import run_script

SYSTEMS = [("examples.synthetic_fab", "--preset small"), ("examples.healthcare_cas", "--preset small")]


class TestPipeline(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="edrl_pipeline_")

    def _ok(self, args, **kw):
        code, out = run_script(args, **kw)
        self.assertEqual(code, 0, msg=out[-4000:])
        return out

    def test_specs_all_presets(self):
        code = (
            "import sys, importlib\n"
            "from framework.system_spec import configure\n"
            "from sim.local import make_local_system\n"
            "sysname, preset = sys.argv[1], sys.argv[2]\n"
            "spec = configure(sysname, ['--preset', preset])\n"
            "s, _ = make_local_system(sysname, ['--preset', preset], scenario_id=0)\n"
            "s.run_until(600)\n"
            "flows = s.wip[:5]\n"
            "assert flows, 'empty system'\n"
            "x = s.encode(s.resources[0], flows)\n"
            "assert x.shape[1] == spec['state_action_dim'], (x.shape, spec)\n"
            "print('ok', sysname, preset, tuple(x.shape))\n"
        )
        for system, _ in SYSTEMS:
            for preset in ("small", "medium", "large"):
                out = self._ok(["-c", code, system, preset])
                self.assertIn("ok", out)

    def test_offline_then_online_then_evaluate(self):
        gpu = torch.cuda.is_available()
        for system, sargs in SYSTEMS:
            name = system.split(".")[-1]
            data = os.path.join(self.tmp, f"data_{name}")
            self._ok(["collect_offline.py", "--system", system, "--system_args", sargs, "--scenarios", "0", "1", "2",
                      "--horizon_time", "1440", "--data_path", data])
            self.assertTrue(os.path.isfile(os.path.join(data, "metadata.pkl.gz")))

            # offline pretraining
            self._ok(["train_offline.py", "--algorithm", "cql_q", "--data_path", data, "--num_iterations", "40",
                      "--save_interval", "20", "--latent_dim", "64", "--num_sampled_seeds", "2",
                      "--results_root", os.path.join(self.tmp, "off"), "--device", "cuda" if gpu else "cpu"])
            offline_ckpt = glob.glob(os.path.join(self.tmp, "off", "*", "*", "checkpoints", "ckpt_final_*.pt"))[-1]

            # online fine-tuning from the offline checkpoint (CPU), and from scratch on GPU if available
            runs = [("cpu", ["--algorithm", "sac", "--use_pretrained", "--load_path", offline_ckpt])]
            if gpu:
                runs.append(("cuda", ["--algorithm", "ppo"]))
            for device, extra in runs:
                self._ok(["train_online.py", "--system", system, "--system_args", sargs, "--train_scenarios", "0", "1",
                          "--sim_duration", "240", "--latent_dim", "64", "--rb_cap", "4000", "--device", device,
                          "--results_root", os.path.join(self.tmp, f"on_{name}_{device}")] + extra)
            online_ckpt = glob.glob(os.path.join(self.tmp, f"on_{name}_cpu", "*", "*", "checkpoints", "ckpt_final_*.pt"))[-1]

            # evaluation of rules and trained checkpoints on test scenarios
            ev = os.path.join(self.tmp, f"eval_{name}")
            self._ok(["evaluate.py", "--system", system, "--system_args", sargs, "--policies", "fifo", "spt",
                      f"sac={online_ckpt}", offline_ckpt, "--scenarios", "100", "101", "--horizon_time", "960",
                      "--latent_dim", "64", "--output_dir", ev])
            with open(os.path.join(ev, "summary.csv")) as f:
                lines = f.read().strip().split("\n")
            self.assertEqual(len(lines), 1 + 4)

    def test_simulate_evaluation_entry_point(self):
        out_dir = os.path.join(self.tmp, "sim_eval")
        self._ok(["simulate.py", "--system", "examples.healthcare_cas", "--system_args", "--preset small",
                  "--agent", "spt", "--warmup_time", "480", "--horizon_time", "960", "--output_dir", out_dir])
        files = glob.glob(os.path.join(out_dir, "*.json"))
        self.assertEqual(len(files), 1)
        with open(files[0]) as f:
            res = json.load(f)
        self.assertGreater(res["decisions"], 10)


if __name__ == "__main__":
    unittest.main()
