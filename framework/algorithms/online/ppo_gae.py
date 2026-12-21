"""PPO with GAE: the conventional state-value baseline for the PPO aggregation.
Selected by `--algorithm ppo --ppo_adv gae` (train_online.py); the simulators keep loading the unchanged 'ppo' agent
(the value head is ignored by their checkpoint loader).

Schulman et al., "High-Dimensional Continuous Control Using Generalized Advantage Estimation" (ICLR 2016) and
"Proximal Policy Optimization Algorithms" (2017).

Identical to framework/algorithms/online/ppo_q.py in data, groups, policy, behavior log-probabilities, ratio, clipping,
entropy bonus, forced-pick mask, advantage normalization/clipping, KL check and optimizer settings (the actor block is
copied verbatim and checked by the tests). It differs only in the advantage and the critic:
  - critic: state-value network V(s) (no Q critics, no target network), trained per event on the GAE returns R_t,
        L_V = mean_g sum_{e in g} w_e * 0.5 * (V(s_e) - R_e)^2      (w_e = 1/N mean, or duration weights)
  - advantage: GAE(gamma, lambda) along the group's events ordered by decision time, with the group feedback only at the
    last event (framework/reward_redistribution.gae_targets). A and R are computed once per sampled batch with V before
    that batch's updates and kept fixed over its --grad_steps epochs (standard PPO).
"""
import numpy as np
import torch
from sklearn.metrics import mean_absolute_percentage_error

from framework.algorithms.online.ppo_q import Algorithm as PPOQAlgorithm
from framework.agent import instantiate_agent
from framework.encoder import d_s_a, d_s
from framework.utils import find_selected_ids_s_a
from framework.policy_likelihood import ordered_pick_log_prob
from framework.reward_redistribution import gae_targets, event_weights, rows_to_events, group_slices


class Algorithm(PPOQAlgorithm):

    def __init__(self, args, device, dtype, stats_path):

        # ppo_q.__init__ is not called: it builds Q critics, which this baseline does not use
        self.args = args
        self.device = device
        self.dtype = dtype
        self.stats_path = stats_path

        self.agent = instantiate_agent(
            agent_type="ppo",
            input_dim=d_s_a,
            state_dim=d_s,
            hidden_dim=args.latent_dim,
            dropout=args.dropout,
            precision=dtype,
            device=device,
            build_value=True,
        ).to(device)

        lr = float(getattr(args, "lr", 1e-5))
        lr_actor  = float(self.args.lr_actor)  if getattr(self.args, "lr_actor",  None) is not None else lr
        lr_critic = float(self.args.lr_critic) if getattr(self.args, "lr_critic", None) is not None else lr

        self.actor_optimizer = torch.optim.Adam(list(self.agent.policy_net.parameters()), lr=lr_actor)
        self.v_optimizer = torch.optim.Adam(list(self.agent.v_net.parameters()), lr=lr_critic)

        # same PPO hyperparameters as ppo_q
        self.clip_eps = float(getattr(args, "ppo_clip_eps", 0.2))
        self.clip_log_ratio = float(getattr(args, "ppo_clip_log_ratio", 7))
        self.entropy_coef = float(getattr(args, "ppo_entropy_coef", 0.01))
        self.adv_clip = float(getattr(args, "ppo_adv_clip", -1))  # negative means no clipping

        # GAE
        self.gae_lambda = float(getattr(args, "gae_lambda", 0.95))
        seq_gamma = getattr(args, "seq_gamma", None)
        self.gae_gamma = float(seq_gamma) if seq_gamma is not None else float(getattr(args, "gamma", 0.99))
        self.terminal = getattr(args, "seq_terminal", "sum")
        self._gae_cache = None  # (data, advantages, returns) of the current batch

        self.init_stats(stats_path)

        print(
            f"Initialized PPO-GAE (V critic) with clip_eps={self.clip_eps}, entropy_coef={self.entropy_coef}, "
            f"gamma={self.gae_gamma}, lambda={self.gae_lambda}, terminal={self.terminal}, adv_clip={self.adv_clip}"
        )


    def _values(self, s_a, sizes):
        """V at the state of each event (state = first d_s features; rows of one event share it, averaged as in ppo_q_v)."""
        return rows_to_events(self.agent(s_a[:, :d_s], which="v").view(-1, 1), sizes).view(-1, 1)


    def train_step(self, data, it, agg_weights=None, event_order=None):

        if event_order is None:
            raise ValueError("PPO-GAE needs the chronological event order of each group")

        args = self.args
        device = self.device
        agent = self.agent

        # ----------------  data unpacking -------------------
        s_a_0, log_prob_0, s_a_0_all, s_a_1, r_event, r_group, group_sizes, s0_sizes, s0_all_sizes, s1_sizes, weights = data

        w_ev = event_weights(group_sizes, agg_weights, device, r_event.dtype)                       # normalized per group
        r_g = torch.stack([r_group[sl].mean() for sl in group_slices(group_sizes)]).view(-1)      # group feedback

        # ----------------  GAE: once per sampled batch, with V before this batch's updates -------------------
        if self._gae_cache is None or self._gae_cache[0] is not data:
            with torch.no_grad():
                agent.eval()
                v_state_old = self._values(s_a_0, s0_sizes)
                v_next_old = self._values(s_a_1, s1_sizes)
                agent.train()
            A, R = gae_targets(r_event.view(-1), v_state_old.view(-1), v_next_old.view(-1), self.gae_gamma, self.gae_lambda,
                               group_sizes, event_order, r_g, terminal=self.terminal)
            self._gae_cache = (data, A.to(device=device, dtype=r_event.dtype).view(-1, 1), R.to(device=device, dtype=r_event.dtype).view(-1, 1))
        adv_per_event = self._gae_cache[1].clone()
        returns = self._gae_cache[2]

        # =========================
        # 1) Value update
        # =========================
        agent.train()
        v0 = self._values(s_a_0, s0_sizes)
        v_loss_list = []
        for sl in group_slices(group_sizes):
            v_loss_list.append((w_ev[sl].view(-1, 1) * 0.5 * (v0[sl] - returns[sl]).pow(2)).sum())
        v_loss = torch.stack(v_loss_list).mean()

        self.v_optimizer.zero_grad(set_to_none=True)
        v_loss.backward()
        torch.nn.utils.clip_grad_norm_(agent.v_net.parameters(), args.grad_clip_maxnorm)
        self.v_optimizer.step()

        q_s = v0.detach().cpu().view(-1)
        t_s = returns.detach().cpu().view(-1)
        del v0

        # =========================
        # 2) PPO actor update with the GAE advantage (block identical to ppo_q.py)
        # =========================

        # -------- normalize and clip advantages if requested --------
        adv_per_event = (adv_per_event - adv_per_event.mean()) / (adv_per_event.std(unbiased=False) + 1e-8)
        if self.adv_clip > 0.0:
            adv_per_event = adv_per_event.clamp(-self.adv_clip, self.adv_clip)

        # -------- current logits --------
        agent.eval()  # no dropout: ratio must compare the same function the simulator sampled from
        pi_curr_logits = agent(s_a_0_all, which="pi").view(-1)
        agent.train()

        # -------- ratio and advantages --------
        start = 0
        start_a = 0
        event_actor_losses = []
        event_advantages = []
        event_entropies = []
        event_ratios = []

        for i, (sz0, sz0_a) in enumerate(zip(s0_sizes, s0_all_sizes)):

            sz0, sz0_a = int(sz0), int(sz0_a)
            end = start + sz0
            end_a = start_a + sz0_a

            # 1. Slice current log probs (regulated) for this specific experience 
            s_a_0_all_slice = s_a_0_all[start_a:end_a]
            curr_logits_slice = pi_curr_logits[start_a:end_a]
            curr_probs_slice, curr_log_probs_slice = self._slice_policy(curr_logits_slice, constraint_regularization=True, s_a_all=s_a_0_all_slice) 

            # 2. Map taken actions back to the full candidate set
            # note: s_a_0 is the 'taken' action tensor
            selected_ids = find_selected_ids_s_a(s_a_0_all[start_a:end_a], s_a_0[start:end]) 
            
            # 3. Calculate Ratio
            curr_log_selected = ordered_pick_log_prob(curr_probs_slice, selected_ids)  # shared with behavior; sums remaining mass without cancellation
            old_logp_selected = log_prob_0[i] # torch.log(probs + 1e-6).sum(), # sum for the case batch/multi select actions
            log_ratio = curr_log_selected - old_logp_selected.detach()
            log_ratio_safe = torch.clamp(log_ratio, -self.clip_log_ratio, self.clip_log_ratio) # clip ratio numerical safety preventing exploding
            ratio = torch.exp(log_ratio_safe)

            # 4. Entropy Calculation
            # Entropy = -sum(p * log_p)
            entropy = -(curr_probs_slice * curr_log_probs_slice).sum() # already normalized

            # 5. PPO Clipping
            adv_i = adv_per_event[i]
            surr1 = ratio * adv_i
            surr2 = ratio.clamp(1.0 - self.clip_eps, 1.0 + self.clip_eps) * adv_i

            # 6. Loss assembly
            actor_loss_i = (-torch.min(surr1, surr2) - self.entropy_coef * entropy) * float(sz0 < sz0_a)  # forced pick (all candidates taken): no decision, no policy gradient
            
            # Collect results
            event_actor_losses.append(actor_loss_i)
            event_advantages.append(adv_i)
            event_entropies.append(entropy.detach())
            event_ratios.append(ratio.detach() if sz0 < sz0_a else torch.ones_like(ratio).detach())

            # Update offsets for next iteration
            start = end
            start_a = end_a

        # -------- actor loss --------
        actor_loss_list = []
        adv_list = []
        ent_list = []
        ratio_list = []
        cursor = 0
        for gs in group_sizes:
            gs = int(gs)
            sl = slice(cursor, cursor + gs)
            actor_loss_list.append(torch.stack(event_actor_losses[sl]).mean())
            adv_list.append(torch.stack(event_advantages[sl]).mean())
            ent_list.append(torch.stack(event_entropies[sl]).mean())
            ratio_list.append(torch.stack(event_ratios[sl]).mean())
            cursor += gs

        actor_loss = torch.stack(actor_loss_list).mean()
        adv_mean = torch.stack(adv_list).mean()
        entropy_mean = torch.stack(ent_list).mean()
        ratio_mean = torch.stack(ratio_list).mean()

        _rs = torch.stack(event_ratios).view(-1)  # KL early stop: approx KL(behavior || current) over real decisions (forced picks have ratio 1)
        _n_dec_true = sum(1 for _a, _b in zip(s0_sizes, s0_all_sizes) if int(_a) < int(_b))  # real decisions in the batch
        _n_dec = max(1, _n_dec_true)
        approx_kl = float(((_rs - 1.0) - torch.log(_rs)).sum()) / _n_dec
        _target_kl = getattr(args, "ppo_target_kl", 0.05)
        if _n_dec_true > 0 and actor_loss.requires_grad and (not _target_kl or approx_kl <= _target_kl):  # skip: no real decision, no gradient (strict masks), or policy drifted too far
            self.actor_optimizer.zero_grad(set_to_none=True)
            actor_loss.backward()
            torch.nn.utils.clip_grad_norm_(agent.policy_net.parameters(), args.grad_clip_maxnorm)
            self.actor_optimizer.step()

        mape = mean_absolute_percentage_error(q_s.numpy(), t_s.numpy())

        return {
            "loss": float((v_loss + actor_loss).detach().cpu().item()),
            "q_value": float(q_s.mean().item()),
            "target_value": float(t_s.mean().item()),
            "mape": mape,
            "loss_td": float(v_loss.detach().cpu().item()),
            "loss_actor": float(actor_loss.detach().cpu().item()),
            "advantage": float(adv_mean.detach().cpu().item()),
            "entropy": float(entropy_mean.detach().cpu().item()),
            "ratio" :  float(ratio_mean.detach().cpu().item()),
        }
