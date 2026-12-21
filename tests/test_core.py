"""
Unit tests of the RL core on the small synthetic fab: encoding contract, replay buffer life cycle, samplers,
aggregation weights, agents and the dispatching runtime.

    python -m unittest discover -s tests -v
"""

import os
import tempfile
import unittest

import numpy as np

from _helpers import configure_default

SPEC = configure_default()

import torch  # noqa: E402

from framework import encoder  # noqa: E402
from framework.agent import instantiate_agent  # noqa: E402
from framework.replay_buffer import allocate_local_buffer  # noqa: E402
from framework.reward import Segment_Aggregator, constraint_penalty  # noqa: E402
from framework.sampler import segment_experiences, latest_experiences, nested_experiences, started_experiences  # noqa: E402
from framework.weighted_aggregation import group_mean, latest_experiences_full  # noqa: E402
from sim.local import make_local_system  # noqa: E402


def run_training_buffer(duration=1500.0, rb_cap=4000, agent="random"):
    """Run the small fab in training mode with an in-process replay buffer."""
    mm_dir = tempfile.mkdtemp(prefix="edrl_test_")
    system, _ = make_local_system("examples.synthetic_fab", ["--preset", "small"], agent=agent, scenario_id=3, seed=0)
    cmd, rb = allocate_local_buffer(rb_cap)
    rt = system.runtime
    rt.config.training_mode = True
    rt.rb, rt.cmd, rt.rb_cap, rt.mm_dir = rb, cmd, rb_cap, mm_dir
    system.run_until(480)
    system.enable_policy_initialization()
    system.run_until(480 + duration)
    return system, {3: rb}, {3: cmd}


class TestEncoding(unittest.TestCase):

    def test_spec_matches_encoder(self):
        self.assertEqual(encoder.d_s_a, SPEC["state_action_dim"])
        self.assertEqual(encoder.d_s, SPEC["state_dim"])
        system, _ = make_local_system("examples.synthetic_fab", ["--preset", "small"], scenario_id=0)
        system.run_until(300)
        res = system.resources[0]
        flows = system.wip[:4]
        s_a = system.encode(res, flows)
        self.assertEqual(tuple(s_a.shape), (len(flows), encoder.d_s_a))
        # the declared feature indices point at the intended features
        for i, f in enumerate(flows):
            self.assertAlmostEqual(float(s_a[i, encoder.constraint_id]), system.constraint_value(f, system.env.now), places=5)
        self.assertTrue(torch.all(s_a[:, encoder.batchable_id] == float(res.group.batch_cap > 1)))

    def test_extract_s_1_started(self):
        x = torch.randn(5, encoder.d_s_a)
        y = encoder.extract_s_1_started(x)
        self.assertEqual(tuple(y.shape), (1, encoder.d_s_a))
        self.assertTrue(torch.equal(y[0, :encoder.d_s], x[0, :encoder.d_s]))
        self.assertTrue(torch.all(y[0, encoder.d_s:] == 0))

    def test_constraint_penalty(self):
        self.assertEqual(constraint_penalty(0.0), 0.0)
        self.assertAlmostEqual(constraint_penalty(2 / 3), -0.5)
        self.assertAlmostEqual(constraint_penalty(1.0), -1.0)
        self.assertEqual(constraint_penalty(5.0), -1.0)


class TestReplayAndSamplers(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.system, cls.rb, cls.cmd = run_training_buffer()

    def test_buffer_life_cycle(self):
        rb = self.rb[3]
        active = rb["active"]
        completed = active & rb["Completed"]
        self.assertGreater(completed.sum(), 100)
        c = rb[completed]
        self.assertTrue(np.all(c["queue_time"] <= c["in_time"]))
        self.assertTrue(np.all(c["in_time"] <= c["out_time"]))
        self.assertTrue(np.allclose(c["process_time"], c["out_time"] - c["in_time"]))
        # every completed experience has readable state-action files of the right width
        for slot in c[:20]:
            for key in ("s_a_0", "s_a_0_all", "s_a_1"):
                arr = np.fromfile(slot[key], dtype=slot["dtype"])
                self.assertEqual(arr.size % encoder.d_s_a, 0)
                self.assertGreater(arr.size, 0)
        # started experiences remain open, at most one per resource
        started = rb[active & ~rb["Completed"]]
        names = [n for n in started["entity_name"]]
        self.assertEqual(len(names), len(set(names)))

    def test_segment_sampler_and_weights(self):
        seg = Segment_Aggregator(gamma=1, delta=1, phi=1)
        out = segment_experiences(self.rb, seg, scenario_list=[3], length=240, gamma=0.9, latest=True,
                                  with_candidate_info=True, with_agg_weights=True)
        s_a_0, logp, s_a_0_all, s_a_1, r_e, r_g, r_el, gs, s0s, s0as, s1s, w, aw = out
        n = sum(gs)
        self.assertEqual(r_e.shape[0], n)
        self.assertEqual(s_a_0.shape[0], sum(s0s))
        self.assertEqual(s_a_1.shape[0], sum(s1s))
        self.assertEqual(s_a_0_all.shape[0], sum(s0as))
        self.assertTrue(torch.all(w == 0.9))
        self.assertAlmostEqual(float(aw.sum()), 1.0, places=5)          # duration weights normalized per group
        self.assertTrue(torch.all(r_g == r_g[0]))                       # one system reward per segment
        self.assertTrue(torch.all(logp <= 1e-6))

    def test_latest_sampler_groups(self):
        out = latest_experiences_full(self.rb, self.cmd, gamma=0.99, scenario_list=[3], threshold=60)
        gs, agg_w = out[7], out[12]
        self.assertEqual(agg_w.shape[0], sum(gs))
        self.assertAlmostEqual(float(agg_w.sum()), 1.0, places=5)
        ref = latest_experiences(self.rb, self.cmd, scenario_list=[3], threshold=60)
        self.assertEqual(ref[4], gs)  # same groups as the original latest sampler

    def test_group_mean(self):
        x = torch.tensor([1.0, 2.0, 3.0, 10.0])
        sl = slice(0, 3)
        self.assertAlmostEqual(float(group_mean(x, sl)), 2.0)
        w = torch.tensor([1.0, 0.0, 1.0, 5.0])
        self.assertAlmostEqual(float(group_mean(x, sl, w)), 2.0)
        w = torch.tensor([0.0, 0.0, 1.0, 5.0])
        self.assertAlmostEqual(float(group_mean(x, sl, w)), 3.0)


class TestAgents(unittest.TestCase):

    def test_select_all_agents(self):
        s_a = torch.rand(7, encoder.d_s_a)
        s_a[:, encoder.constraint_id] = 0.1

        class F:
            def __init__(self, t):
                self.t = t

            def get_last_move_out_time(self):
                return self.t

        items = [F(t) for t in range(7)]
        for name in ["random", "fifo", "spt", "dql", "sac", "ppo", "ppo_q_v", "cql_q", "cql_ac", "iql"]:
            agent = instantiate_agent(name, input_dim=encoder.d_s_a, state_dim=encoder.d_s, hidden_dim=64, dropout=0.0,
                                      precision=torch.float32, explore_mode=False, device="cpu")
            i, row, p = agent.select(s_a=s_a, batch_list=items, batch=False)
            self.assertTrue(0 <= int(i) < 7, name)
            ids, rows, _ = agent.select(s_a=s_a, batch_list=items, batch=True, batch_max=3)
            self.assertEqual(len(ids), 3, name)
            self.assertEqual(len(set(ids)), 3, name)

    def test_constraint_bias_strict(self):
        s_a = torch.rand(6, encoder.d_s_a)
        s_a[:, encoder.constraint_id] = 0.0
        s_a[4, encoder.constraint_id] = 1.2  # deadline exceeded
        for name in ["random", "spt", "sac"]:
            agent = instantiate_agent(name, input_dim=encoder.d_s_a, state_dim=encoder.d_s, hidden_dim=64, dropout=0.0,
                                      precision=torch.float32, explore_mode=False, device="cpu", use_constraint_bias=True)
            i, _, _ = agent.select(s_a=s_a, batch_list=list(range(6)), batch=False)
            self.assertEqual(int(i), 4, name)

    def test_checkpoint_roundtrip(self):
        a = instantiate_agent("sac", input_dim=encoder.d_s_a, state_dim=encoder.d_s, hidden_dim=64, dropout=0.0,
                              precision=torch.float32, device="cpu")
        b = instantiate_agent("sac", input_dim=encoder.d_s_a, state_dim=encoder.d_s, hidden_dim=64, dropout=0.0,
                              precision=torch.float32, device="cpu")
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "agent.pt")
            a.save_chpt(path)
            b.load_chpt(path)
        x = torch.rand(5, encoder.d_s_a)
        self.assertTrue(torch.allclose(a(x, which="pi"), b(x, which="pi")))


class TestRuntime(unittest.TestCase):

    def test_reproducible_and_policy_dependent(self):
        def run(agent):
            s, _ = make_local_system("examples.synthetic_fab", ["--preset", "small"], agent=agent, scenario_id=1, seed=0)
            s.run_until(480)
            s.enable_policy_initialization()
            s.run_until(2400)
            return s.results()

        a, b, c = run("fifo"), run("fifo"), run("spt")
        self.assertEqual(a, b)                               # same scenario, same policy -> same result
        self.assertNotEqual(a["mean_wait"], c["mean_wait"])  # the policy matters
        self.assertGreater(a["decisions"], 100)


if __name__ == "__main__":
    unittest.main()
