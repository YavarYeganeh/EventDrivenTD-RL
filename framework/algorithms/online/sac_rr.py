"""SAC with reward-redistribution baselines for the TD-aggregation isolation. Selected by
`--algorithm sac --credit {rd, rudder, seq}` (train_online.py); the simulators keep loading the unchanged SAC agent.

Identical to framework/algorithms/online/sac.py (twin-Q critic, soft target, target soft update, actor, alpha,
dropout handling, gradient clipping, statistics) except the critic objective: per-event soft TD on redistributed
credit instead of the aggregated group residual. See framework/reward_redistribution.py for the formulations.
`credit='td_agg'` reproduces sac.py exactly and is used only by the regression test.
"""
import csv
import os

import numpy as np
import torch
from sklearn.metrics import mean_absolute_percentage_error

from framework.algorithms.online.sac import Algorithm as SACAlgorithm, soft_update
from framework.weighted_aggregation import group_mean
from framework.encoder import d_s_a
from framework.reward_redistribution import (
    ReturnDecomposition, Rudder, sequence_targets, event_weights, rows_to_events, group_slices,
)

CREDITS = ("td_agg", "rd", "rudder", "seq")
NEEDS_ORDER = ("rudder", "seq")


class Algorithm(SACAlgorithm):

    def __init__(self, args, device, dtype, stats_path):

        super().__init__(args, device, dtype, stats_path)

        self.credit = getattr(args, "credit", "td_agg")
        assert self.credit in CREDITS, f"unknown credit baseline {self.credit}"

        lr = float(getattr(args, "lr", 5e-5))
        lr_critic = float(args.lr_critic) if getattr(args, "lr_critic", None) is not None else lr
        lr_credit = float(args.lr_credit) if getattr(args, "lr_credit", None) is not None else lr_critic

        self.credit_model = None
        if self.credit == "rd":
            K = getattr(args, "rd_K", 0)
            self.credit_model = ReturnDecomposition(d_s_a, args.latent_dim, args.dropout, dtype, K=K).to(device)
        elif self.credit == "rudder":
            self.credit_model = Rudder(d_s_a, int(getattr(args, "rudder_hidden", 256)), dtype,
                                       aux_coef=float(getattr(args, "rudder_aux", 0.5)),
                                       weight_floor=float(getattr(args, "credit_weight_floor", 0.1))).to(device)
        if self.credit_model is not None:
            self.credit_optimizer = torch.optim.Adam(self.credit_model.parameters(), lr=lr_credit)

        seq_gamma = getattr(args, "seq_gamma", None)
        self.seq_gamma = float(seq_gamma) if seq_gamma is not None else float(getattr(args, "gamma", 0.99))
        seq_n = getattr(args, "seq_n", 0)
        self.seq_n = int(seq_n) if seq_n else None
        self.seq_terminal = getattr(args, "seq_terminal", "sum")

        self.credit_stats_path = os.path.join(os.path.dirname(stats_path), "credit_stats.csv")
        with open(self.credit_stats_path, mode="w", newline="") as f:
            csv.writer(f).writerow(["iteration", "credit", "avg_loss_credit", "avg_group_fit_abs_err",
                                    "avg_r_tilde_mean", "avg_r_tilde_std", "avg_r_tilde_absmax"])
        self.credit_hist = []

        print(f"Credit baseline: {self.credit} | lr_credit={lr_credit} | rd_K={getattr(args, 'rd_K', 0)} | "
              f"seq_gamma={self.seq_gamma} seq_n={self.seq_n} seq_terminal={self.seq_terminal}")


    def credit_state_dict(self):
        return None if self.credit_model is None else self.credit_model.state_dict()


    def record_stats(self, stats, rewards, reward_elements, it):

        super().record_stats(stats, rewards, reward_elements, it)
        self.credit_hist.append([stats.get(k, np.nan) for k in
                                 ("loss_credit", "group_fit_abs_err", "r_tilde_mean", "r_tilde_std", "r_tilde_absmax")])
        if it % self.args.valid_interval == 0:
            h = np.array(self.credit_hist, dtype=np.float64).reshape(-1, 5)
            avg = [float(np.nanmean(c)) if np.isfinite(c).any() else np.nan for c in h.T]  # seq has no reward model: NaN columns
            self.credit_hist = []
            with open(self.credit_stats_path, mode="a", newline="") as f:
                csv.writer(f).writerow([it, self.credit] + avg)


    def _credit_step(self, s_a_0, s0_sizes, group_sizes, w_ev, r_g, event_order):
        """One gradient step of the credit model on this batch, then the (detached) redistributed credit per event."""

        args = self.args
        if self.credit == "rd":
            self.credit_model.train()
            loss_c, pred = self.credit_model.loss(s_a_0, s0_sizes, group_sizes, w_ev, r_g)
        else:  # rudder
            x_e = rows_to_events(s_a_0, s0_sizes).detach()
            self.credit_model.train()
            loss_c, pred = self.credit_model.loss(x_e, group_sizes, w_ev, r_g, event_order)

        self.credit_optimizer.zero_grad(set_to_none=True)
        loss_c.backward()
        torch.nn.utils.clip_grad_norm_(self.credit_model.parameters(), args.grad_clip_maxnorm)
        self.credit_optimizer.step()

        if self.credit == "rd":
            r_tilde = self.credit_model.redistribute(s_a_0, s0_sizes, group_sizes, w_ev, r_g)
        else:
            self.credit_model.eval()
            r_tilde = self.credit_model.redistribute(x_e, group_sizes, w_ev, r_g, event_order)

        return float(loss_c.detach().cpu().item()), float((pred - r_g).abs().mean().cpu().item()), r_tilde.detach()


    def train_step(self, data, it, agg_weights=None, event_order=None):  # agg_weights: Eq. 13 duration weights; None = mean (Eq. 12)

        if self.credit in NEEDS_ORDER and event_order is None:
            raise ValueError(f"credit '{self.credit}' needs the chronological event order of each group")

        args = self.args
        device = self.device
        agent = self.agent
        target_agent = self.target_agent

        # ----------------  data unpacking -------------------
        s_a_0, log_prob_0, s_a_0_all, s_a_1, r_event, r_group, group_sizes, s0_sizes, s0_all_sizes, s1_sizes, weights = data

        # ----------------  necessary prep for the update loop -------------------
        rewards = r_event + r_group
        gammas = weights

        # =========================
        # 0) credit model (baselines only)
        # =========================
        credit_stats = {}
        if self.credit != "td_agg":
            w_ev = event_weights(group_sizes, agg_weights, device, r_event.dtype)                       # normalized per group
            r_g = torch.stack([r_group[sl].mean() for sl in group_slices(group_sizes)]).view(-1)      # = shared_r_group of sac.py
            r_tilde = None
            if self.credit in ("rd", "rudder"):
                loss_c, fit_err, r_tilde = self._credit_step(s_a_0, s0_sizes, group_sizes, w_ev, r_g, event_order)
                credit_stats = dict(loss_credit=loss_c, group_fit_abs_err=fit_err,
                                    r_tilde_mean=float(r_tilde.mean().cpu().item()),
                                    r_tilde_std=float(r_tilde.std().cpu().item()) if r_tilde.numel() > 1 else 0.0,
                                    r_tilde_absmax=float(r_tilde.abs().max().cpu().item()))

        # ----------------  forward passes  -------------------
        agent.train()

        # =========================
        # 1) Twin-Q critic update
        # =========================
        q1_taken = agent(s_a_0, which="q1").view(-1)
        q2_taken = agent(s_a_0, which="q2").view(-1)

        # target
        with torch.no_grad():
            qmin_next_all = target_agent(s_a_1, which="q_min").view(-1)  # single call, no q1/q2 copies kept

        # next-state policy logits on all next candidates (online actor); it's grad isn't necessary
        with torch.no_grad():
            agent.eval()  # no dropout in bootstrap targets
            pi_next_logits_all = agent(s_a_1, which="pi").view(-1)
            agent.train()

        # ----------------  per-resource aggregation (also handles batch resources) -----------
        q1_list, q2_list, qmin_list, t_list = [], [], [], []
        start0 = 0
        start1 = 0

        alpha_t = float(self.log_alpha.exp().detach().cpu().item())
        self.alpha = alpha_t

        for sz0, sz1 in zip(s0_sizes, s1_sizes):

            sz0 = int(sz0)
            sz1 = int(sz1)
            end0 = start0 + sz0
            end1 = start1 + sz1

            # mean Q over for the case it's a batch resource
            q1_list.append(q1_taken[start0:end0].mean())
            q2_list.append(q2_taken[start0:end0].mean())
            qmin_list.append(torch.min(q1_taken[start0:end0], q2_taken[start0:end0]).mean())

            # policy distribution over next candidate set
            logits_slice = pi_next_logits_all[start1:end1].view(-1)
            probs, log_probs = self._slice_policy(logits_slice)

            # soft value: E_pi[ Q - alpha * log pi ]
            slice_q = qmin_next_all[start1:end1].view(-1)
            soft_q = slice_q - alpha_t * log_probs

            t_list.append((probs * soft_q).sum())

            start0, start1 = end0, end1

        q1_value = torch.stack(q1_list).unsqueeze(1).to(device)
        q2_value = torch.stack(q2_list).unsqueeze(1).to(device)
        qmin_value = torch.stack(qmin_list).unsqueeze(1).to(device)
        t_value = torch.stack(t_list).unsqueeze(1).to(device)
        del q1_list, q2_list, qmin_list, t_list
        del pi_next_logits_all, qmin_next_all

        td_list, q_s, t_s = [], [], []

        if self.credit == "td_agg":   # sac.py objective, unchanged (regression reference)

            # reward contribution
            td1_r_g = q1_value - r_event - gammas * t_value
            td2_r_g = q2_value - r_event - gammas * t_value

            cursor = 0
            for gs in group_sizes:
                gs = int(gs)
                sl = slice(cursor, cursor + gs)
                shared_r_group = r_group[sl].mean()

                td1 = group_mean(td1_r_g, sl, agg_weights) - shared_r_group
                td2 = group_mean(td2_r_g, sl, agg_weights) - shared_r_group

                td_g = 0.5 * (td1.pow(2) + td2.pow(2))
                td_list.append(td_g)

                q_s.append(qmin_value[sl].detach())
                t_s.append((rewards + gammas * t_value)[sl].detach())
                cursor += gs

            del td1_r_g, td2_r_g

        else:   # baselines: per-event soft TD on redistributed credit, losses aggregated with the same weights

            with torch.no_grad():
                if self.credit == "seq":
                    v_state = self._soft_value_at_decision(s_a_0_all, s0_all_sizes, alpha_t) if self.seq_n is not None else None
                    y = sequence_targets(r_event.view(-1), t_value.view(-1), self.seq_gamma, group_sizes, event_order, r_g,
                                         terminal=self.seq_terminal, n=self.seq_n, v_state=v_state)
                    y = y.to(device=device, dtype=q1_value.dtype).view(-1, 1)
                else:
                    y = r_event + r_tilde.view(-1, 1).to(dtype=q1_value.dtype) + gammas * t_value

            for sl in group_slices(group_sizes):
                ws = w_ev[sl].view(-1, 1).to(dtype=q1_value.dtype)
                td_g = (ws * 0.5 * ((q1_value[sl] - y[sl]).pow(2) + (q2_value[sl] - y[sl]).pow(2))).sum()
                td_list.append(td_g)
                q_s.append(qmin_value[sl].detach())
                t_s.append(y[sl].detach())

            del y

        critic_loss = torch.stack(td_list).mean()
        loss_td = critic_loss

        self.critic_optimizer.zero_grad(set_to_none=True)
        critic_loss.backward()
        torch.nn.utils.clip_grad_norm_(list(agent.q_net1.parameters()) + list(agent.q_net2.parameters()), args.grad_clip_maxnorm)
        self.critic_optimizer.step()

        # free critic intermediates after backward + step
        del q1_taken, q2_taken, td_list, q1_value, q2_value, qmin_value, t_value

        # move MAPE stats to CPU immediately and free GPU tensors
        q_s_cpu = torch.cat(q_s, dim=0).cpu().view(-1)
        del q_s
        t_s_cpu = torch.cat(t_s, dim=0).cpu().view(-1)
        del t_s

        # ------------- soft target update -------------------
        soft_update(self.agent, self.target_agent, self.target_tau)

        # =========================
        # 2) SAC actor + alpha update (identical to sac.py)
        # =========================

        # -------- current logits --------
        # no-grad Q first, so it does not coexist with the policy graph peak
        agent.eval()  # actor, its entropy (alpha) and its Q use the executed (dropout-free) functions
        with torch.no_grad():
            qmin_all = agent(s_a_0_all, which="q_min").view(-1)

        pi_curr_logits = agent(s_a_0_all, which="pi").view(-1)
        agent.train()


        # -------- actor and alpha terms --------
        start = 0
        start_a = 0
        event_actor_losses = []
        event_entropies = []

        for sz0, sz0_a in zip(s0_sizes, s0_all_sizes):

            sz0, sz0_a = int(sz0), int(sz0_a)
            end = start + sz0
            end_a = start_a + sz0_a

            logits_slice = pi_curr_logits[start_a:end_a]
            probs, log_probs = self._slice_policy(logits_slice)
            q_slice = qmin_all[start_a:end_a]

            actor_loss_i = (probs * (alpha_t * log_probs - q_slice)).sum()
            entropy = - (probs * log_probs).sum()

            event_actor_losses.append(actor_loss_i)
            event_entropies.append(entropy.detach())  # stats-only, already detached

            start = end
            start_a = end_a

        # free the no_grad actor-side Q tensors – not needed beyond here
        del qmin_all

        # -------- actor / alpha group aggregation --------
        actor_loss_list = []
        alpha_loss_list = []
        ent_list = []
        cursor = 0
        for gs in group_sizes:
            gs = int(gs)
            sl = slice(cursor, cursor + gs)

            actor_loss_list.append(torch.stack(event_actor_losses[sl]).mean())
            ent_list.append(torch.stack(event_entropies[sl]).mean())

            if self.auto_alpha:
                te = []
                for i in range(cursor, cursor + gs):
                    te.append(self._event_target_entropy(int(s0_all_sizes[i])))
                target_entropy_g = torch.tensor(te, device=device, dtype=torch.float32)

                log_pi_g = - torch.stack(event_entropies[sl]) # negative as entropy is it's negative
                alpha_loss_sl = - (self.log_alpha * (log_pi_g + target_entropy_g).detach()) # self.log_alpha surrogate for stable grad instead of log_alpha.exp() = alpha
                dm = torch.tensor([float(int(s0_sizes[i]) < int(s0_all_sizes[i])) for i in range(cursor, cursor + gs)], device=device, dtype=alpha_loss_sl.dtype)  # forced picks excluded from alpha
                alpha_loss_list.append((alpha_loss_sl * dm).sum() / dm.sum().clamp(min=1.0))

            cursor += gs

        del event_actor_losses, event_entropies

        actor_loss = torch.stack(actor_loss_list).mean()
        entropy_mean = torch.stack(ent_list).mean().cpu()
        del actor_loss_list, ent_list

        self.actor_optimizer.zero_grad(set_to_none=True)
        actor_loss.backward()
        torch.nn.utils.clip_grad_norm_(agent.policy_net.parameters(), args.grad_clip_maxnorm)
        self.actor_optimizer.step()

        del pi_curr_logits  # free actor graph after step

        if self.auto_alpha:

            alpha_loss = torch.stack(alpha_loss_list).mean()
            del alpha_loss_list

            if any(int(_a) < int(_b) for _a, _b in zip(s0_sizes, s0_all_sizes)):  # no real decision in the batch: skip (Adam momentum would still move alpha)
                self.alpha_optimizer.zero_grad(set_to_none=True)
                alpha_loss.backward()
                self.alpha_optimizer.step()
            alpha_loss_item = float(alpha_loss.detach().cpu().item())

            alpha_t = float(self.log_alpha.exp().detach().cpu().item())
            self.alpha = alpha_t

        else:
            del alpha_loss_list
            alpha_loss_item = 0.0

        mape = mean_absolute_percentage_error(q_s_cpu.numpy(), t_s_cpu.numpy())

        total_loss = critic_loss + actor_loss
        if self.auto_alpha:
            total_loss = total_loss + alpha_loss.detach()

        out = {
            "loss": float(total_loss.detach().cpu().item()),
            "q_value": float(q_s_cpu.mean().item()),
            "target_value": float(t_s_cpu.mean().item()),
            "mape": mape,
            "loss_td": float(loss_td.detach().cpu().item()),
            "loss_actor": float(actor_loss.detach().cpu().item()),
            "loss_alpha": alpha_loss_item,
            "alpha": float(self.alpha),
            "entropy": float(entropy_mean.item()),
        }
        out.update(credit_stats)
        return out


    @torch.no_grad()
    def _soft_value_at_decision(self, s_a_0_all, s0_all_sizes, alpha_t):
        """Vbar(s_e) = E_pi[min Qbar(s_e, .) - alpha log pi(.|s_e)] over each event's own candidate set (sequence TD, finite n)."""
        agent = self.agent
        agent.eval()
        logits = agent(s_a_0_all, which="pi").view(-1)
        agent.train()
        qmin_t = self.target_agent(s_a_0_all, which="q_min").view(-1)
        v, start = [], 0
        for sz in s0_all_sizes:
            end = start + int(sz)
            probs, log_probs = self._slice_policy(logits[start:end])
            v.append((probs * (qmin_t[start:end] - alpha_t * log_probs)).sum())
            start = end
        return torch.stack(v)
