"""Likelihood of an ordered draw without replacement, shared by actor and learner."""
import torch


def ordered_pick_conditionals(probs, selected_ids):
    """Return P(draw_j | earlier draws) in the supplied selection order.

    Sum the actual remaining mass; never subtract a rounded prefix from 1.
    Callers compute softmax in float64 so tiny positive masses and their
    gradients survive before this function is called. A zero-mass draw has
    probability zero, including when all remaining weights are zero; this
    does not invent support for a masked-out action.
    """
    remaining = probs.reshape(-1).to(torch.float64)
    selected = torch.as_tensor(selected_ids, device=remaining.device, dtype=torch.long).reshape(-1)
    conditionals = []
    for idx in selected.unbind():
        mass = remaining.sum()
        # Avoid 0/0 on impossible draws / fully masked tails. Do not floor
        # positive mass: even 1e-100 can be a valid remaining normalizer.
        denominator = torch.where(mass > 0, mass, torch.ones_like(mass))
        conditionals.append(remaining[idx] / denominator)
        remaining = remaining.scatter(0, idx.reshape(1), 0.0)
    if not conditionals:
        return remaining[:0]
    return torch.stack(conditionals)


def ordered_pick_log_prob(probs, selected_ids):
    """Match reward.extract_started's existing log(p + 1e-12) convention."""
    return torch.log(ordered_pick_conditionals(probs, selected_ids) + 1e-12).sum()
