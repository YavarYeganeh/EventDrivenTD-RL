"""Reward-redistribution baselines for isolating the TD aggregation layer.

All baselines see the SAME groups, aggregation weights w_e, event rewards r^e, group feedback r^g, discount and
soft target as the TD-aggregation critic (sac.py). They differ only in how the group feedback becomes per-event
credit r~_e, which then enters ordinary per-event soft TD:

  rd      Return decomposition, RRD of Ren et al. (ICLR 2022) with full-group sampling (K = N), K < N optional.
          Reward model f_phi(s,a) (same architecture as one critic head), trained from scratch on
              L(phi) = mean_g ( sum_{e in g} w_e f_phi(x_e) - r^g )^2            (K = None: full group)
              L(phi) = mean_g ( (N_g/K) sum_{e in I_g} w_e f_phi(x_e) - r^g )^2  (K < N_g: uniform K-subset I_g)
          r~_e = f_phi(x_e)  ->  sum_e w_e r~_e = r^g is the fitted constraint (same aggregate as Eq. 12/13).

  rudder  RUDDER redistribution (Arjona-Medina et al., NeurIPS 2019). Events of a group are ordered by decision time
          (queue_time, ties by buffer order). An LSTM reads the prefix h_t = (x_1, ..., x_t) and predicts r^g:
              L = mean_g [ (F(h_T) - r^g)^2 + c_aux * mean_t (F(h_t) - r^g)^2 ]   (continuous-prediction auxiliary task)
          Contributions D_t = F(h_t) - F(h_{t-1}), F(h_0) = 0, with the final prediction error added at the last
          step (D_T += r^g - F(h_T)), so sum_t D_t = r^g exactly. In the aggregator's units, r~_t = D_t / w~_t with
          w~_t = max(w_t, floor / N); a uniform shift then restores sum_t w_t r~_t = r^g exactly (the shift is zero
          unless the floor is active). Mean aggregation: r~_t = N D_t (return equivalence with total N r^g).

  seq     Truncated discounted-sequence TD with the feedback only at the last event. Events ordered as for RUDDER and
          treated as one trajectory; reward r_t = r^e_t + 1[t = T] r~_T, with r~_T = N_g r^g ('sum', default: the
          group total under uniform credit, identical to the matched constraint for mean aggregation) or r^g ('raw').
              n = None : G_t = sum_{k=t}^{T} g^{k-t} r_k + g^{T-t+1} Vbar(s'_T)        (truncated at the segment end)
              n finite : G_t = sum_{k=t}^{t+n-1} g^{k-t} r_k + g^n Vbar(s_{t+n})  if t+n <= T, else the n = None form
          Vbar is the soft value E_pi[min Qbar - alpha log pi] used by sac.py. Uncorrected multi-step returns
          (no importance correction); entropy bonuses of intermediate events are not added.

  gae     (PPO, framework/algorithms/online/ppo_gae.py) GAE(gamma, lambda) on the same ordered trajectory with the feedback
          only at the last event; see gae_targets.

Critic loss for every SAC baseline (both twins, same 0.5 factor as sac.py):
    L_Q = mean_g sum_{e in g} w_e * 0.5 * [ (Q1_e - y_e)^2 + (Q2_e - y_e)^2 ],   y_e = r^e_e + r~_e + g_e Vbar(s'_e)
(seq: y_e = G_e). With mean aggregation w_e = 1/N_g, i.e. the ordinary per-event mean squared TD error.
"""
import math

import numpy as np
import torch
import torch.nn as nn


# ----------------------------------------------------------------------------------------------- helpers
def group_slices(group_sizes):
    out, c = [], 0
    for g in group_sizes:
        g = int(g)
        out.append(slice(c, c + g))
        c += g
    return out


def event_weights(group_sizes, agg_weights, device, dtype):
    """Per-event aggregation weights, normalized within each group: 1/N_g (mean, Eq. 12) or duration weights (Eq. 13)."""
    if agg_weights is None:
        return torch.cat([torch.full((int(g),), 1.0 / int(g), device=device, dtype=dtype) for g in group_sizes])
    w = agg_weights.reshape(-1).to(device=device, dtype=dtype)
    return torch.cat([w[sl] / w[sl].sum() for sl in group_slices(group_sizes)])


def rows_to_events(x, sizes):
    """Mean over the rows of each event (batch resources have several selected rows), as sac.py averages Q."""
    sizes = [int(s) for s in sizes]
    if all(s == 1 for s in sizes):
        return x
    return torch.stack([t.mean(dim=0) for t in torch.split(x, sizes, dim=0)])


def critic_mlp(input_dim, hidden_dim, dropout, dtype, out_dim=1):
    """Same architecture as one critic head (AC_Agent._build_network)."""
    return nn.Sequential(
        nn.Linear(input_dim, hidden_dim, dtype=dtype), nn.ReLU(), nn.Dropout(dropout),
        nn.Linear(hidden_dim, hidden_dim // 2, dtype=dtype), nn.ReLU(), nn.Dropout(dropout),
        nn.Linear(hidden_dim // 2, hidden_dim // 4, dtype=dtype), nn.ReLU(),
        nn.Linear(hidden_dim // 4, out_dim, dtype=dtype),
    )


# ----------------------------------------------------------------------------------------------- RD / RRD
class ReturnDecomposition(nn.Module):

    def __init__(self, input_dim, hidden_dim, dropout, dtype, K=None):
        super().__init__()
        self.f = critic_mlp(input_dim, hidden_dim, dropout, dtype)
        self.K = None if (K is None or int(K) <= 0) else int(K)

    def event_credit(self, s_a_0, s0_sizes):
        return rows_to_events(self.f(s_a_0).view(-1, 1), s0_sizes).view(-1)

    def loss(self, s_a_0, s0_sizes, group_sizes, w, r_g):
        f_e = self.event_credit(s_a_0, s0_sizes)
        preds = []
        for sl in group_slices(group_sizes):
            fs, ws = f_e[sl], w[sl]
            n = fs.shape[0]
            if self.K is None or self.K >= n:
                preds.append((ws * fs).sum())
            else:
                idx = torch.randperm(n, device=fs.device)[: self.K]
                preds.append((n / self.K) * (ws[idx] * fs[idx]).sum())
        pred = torch.stack(preds)
        return (pred - r_g).pow(2).mean(), pred.detach()

    @torch.no_grad()
    def redistribute(self, s_a_0, s0_sizes, group_sizes, w, r_g):
        was_training = self.training
        self.eval()
        r = self.event_credit(s_a_0, s0_sizes)
        self.train(was_training)
        return r


# ----------------------------------------------------------------------------------------------- RUDDER
class Rudder(nn.Module):

    def __init__(self, input_dim, hidden_dim, dtype, aux_coef=0.5, weight_floor=0.1):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(input_dim + 1, hidden_dim, dtype=dtype), nn.ReLU())
        self.lstm = nn.LSTM(hidden_dim, hidden_dim, batch_first=True, dtype=dtype)
        self.head = nn.Linear(hidden_dim, 1, dtype=dtype)
        self.aux_coef = float(aux_coef)
        self.weight_floor = float(weight_floor)

    def _sequences(self, x_e, w, group_sizes, orders):
        """Ordered per-group input sequences; input = event features + log(N w_e) (0 under mean aggregation)."""
        seqs, ws = [], []
        for sl, order in zip(group_slices(group_sizes), orders):
            n = sl.stop - sl.start
            o = torch.as_tensor(order, device=x_e.device, dtype=torch.long)
            ww = w[sl][o]
            feat = torch.log((n * ww).clamp_min(1e-12)).view(-1, 1)
            seqs.append(torch.cat([x_e[sl][o], feat], dim=1))
            ws.append(ww)
        return seqs, ws

    def _predict(self, seqs):
        lengths = [s.shape[0] for s in seqs]
        padded = nn.utils.rnn.pad_sequence(seqs, batch_first=True)
        h = self.enc(padded)
        packed = nn.utils.rnn.pack_padded_sequence(h, torch.tensor(lengths), batch_first=True, enforce_sorted=False)
        out, _ = self.lstm(packed)
        out, _ = nn.utils.rnn.pad_packed_sequence(out, batch_first=True, total_length=max(lengths))
        pred = self.head(out).squeeze(-1)
        return [pred[i, :L] for i, L in enumerate(lengths)]

    def loss(self, x_e, group_sizes, w, r_g, orders):
        seqs, _ = self._sequences(x_e, w, group_sizes, orders)
        preds = self._predict(seqs)
        losses, finals = [], []
        for p, rg in zip(preds, r_g):
            losses.append((p[-1] - rg).pow(2) + self.aux_coef * (p - rg).pow(2).mean())
            finals.append(p[-1].detach())
        return torch.stack(losses).mean(), torch.stack(finals)

    @torch.no_grad()
    def redistribute(self, x_e, group_sizes, w, r_g, orders):
        seqs, ws = self._sequences(x_e, w, group_sizes, orders)
        preds = self._predict(seqs)
        out = torch.empty(sum(int(g) for g in group_sizes), device=x_e.device, dtype=x_e.dtype)
        for sl, order, p, ww, rg in zip(group_slices(group_sizes), orders, preds, ws, r_g):
            n = p.shape[0]
            d = p - torch.cat([p.new_zeros(1), p[:-1]])          # D_t = F(h_t) - F(h_{t-1}), F(h_0) = 0
            d[-1] = d[-1] + (rg - p[-1])                          # final correction: sum_t D_t = r^g
            r = d / ww.clamp_min(self.weight_floor / n)           # aggregator units: sum_t w_t r_t = sum_t D_t
            r = r + (rg - (ww * r).sum())                         # exact constraint (nonzero only if the floor binds)
            o = torch.as_tensor(order, device=x_e.device, dtype=torch.long)
            seg = torch.empty_like(r)
            seg[o] = r                                            # back to the sampler's event order
            out[sl] = seg
        return out


# ----------------------------------------------------------------------------------------------- truncated sequence TD
def sequence_targets(r_event, t_value, gammas_seq, group_sizes, orders, r_g, terminal="sum", n=None, v_state=None):
    """Truncated discounted-sequence targets G_e (float64 on CPU, no gradient). Feedback only at the last event.

    r_event, t_value: [E] per event (t_value = soft value at the event's own next state, as in sac.py).
    v_state: [E] soft value at each event's own decision state (needed only for finite n).
    """
    r_event = r_event.detach().double().cpu().numpy().reshape(-1)
    t_value = t_value.detach().double().cpu().numpy().reshape(-1)
    v_state = None if v_state is None else v_state.detach().double().cpu().numpy().reshape(-1)
    g = float(gammas_seq)
    out = np.empty_like(r_event)
    for sl, order, rg in zip(group_slices(group_sizes), orders, r_g.detach().double().cpu().numpy().reshape(-1)):
        o = np.asarray(order, dtype=np.int64)
        N = len(o)
        r = r_event[sl][o].copy()
        r[-1] += (N * rg) if terminal == "sum" else rg
        G = np.empty(N + 1)
        G[N] = t_value[sl][o][-1]                                   # Vbar(s'_T): boundary bootstrap
        for t in range(N - 1, -1, -1):
            G[t] = r[t] + g * G[t + 1]
        G = G[:N]
        if n is not None and n < N:
            vs = v_state[sl][o]
            head = np.arange(N - n)                                  # events with t + n <= T (0-based: t + n < N)
            Gn = G.copy()
            Gn[head] = G[head] - g ** n * G[head + n] + g ** n * vs[head + n]
            G = Gn
        seg = np.empty(N)
        seg[o] = G
        out[sl] = seg
    return torch.from_numpy(out)


def gae_targets(r_event, v_state, v_next, gamma, lam, group_sizes, orders, r_g, terminal="sum"):
    """GAE(gamma, lambda) on each ordered group, truncated at the segment end (float64 on CPU, no gradient).

    Same trajectory view as the sequence TD baseline: r_t = r^e_t + 1[t = T] r~_T (r~_T = N r^g 'sum' or r^g 'raw'),
        delta_t = r_t + gamma V(s_{t+1}) - V(s_t),  s_{t+1} = decision state of the next event in the group (t < T),
        delta_T = r_T + gamma V(s'_T),             s'_T   = the last event's own next state (bootstrap),
        A_t = sum_{l >= 0} (gamma lambda)^l delta_{t+l} (within the group),  R_t = A_t + V(s_t).
    v_state: [E] V at each event's decision state; v_next: [E] V at each event's own next state.
    Returns (A, R) in the sampler's event order.
    """
    r_event = r_event.detach().double().cpu().numpy().reshape(-1)
    v_state = v_state.detach().double().cpu().numpy().reshape(-1)
    v_next = v_next.detach().double().cpu().numpy().reshape(-1)
    g, gl = float(gamma), float(gamma) * float(lam)
    A_out, R_out = np.empty_like(r_event), np.empty_like(r_event)
    for sl, order, rg in zip(group_slices(group_sizes), orders, r_g.detach().double().cpu().numpy().reshape(-1)):
        o = np.asarray(order, dtype=np.int64)
        N = len(o)
        r = r_event[sl][o].copy()
        r[-1] += (N * rg) if terminal == "sum" else rg
        V = v_state[sl][o]
        V_next = np.append(V[1:], v_next[sl][o][-1])
        delta = r + g * V_next - V
        A = np.empty(N)
        acc = 0.0
        for t in range(N - 1, -1, -1):
            acc = delta[t] + gl * acc
            A[t] = acc
        a_seg, r_seg = np.empty(N), np.empty(N)
        a_seg[o], r_seg[o] = A, A + V
        A_out[sl], R_out[sl] = a_seg, r_seg
    return torch.from_numpy(A_out), torch.from_numpy(R_out)


def decision_order(queue_times):
    """Chronological order of the events of one group: by queue_time, ties by the sampler's (buffer) order."""
    return np.argsort(np.asarray(queue_times, dtype=np.float64), kind="stable")
