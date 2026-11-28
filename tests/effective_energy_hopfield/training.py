"""Full-batch training on cached cues with the balanced experiment's objective."""

import math

import torch
from torch.nn import functional as F

from tests.vae_single_image_memory.train_balanced import set_learning_rate


def normalized_gram(experts, initial):
    """Small expert-by-expert matrix for the normalized full-parameter MSE."""
    deltas = (experts.detach() - initial.detach()).double()
    variance = experts.detach().var(unbiased=False).clamp_min(1e-8).double()
    return (deltas @ deltas.T) / experts.shape[1] / variance


def loss_terms(weights, targets, gram):
    """Same clamped-log cross-entropy and normalized parameter loss as the baseline."""
    ce = F.nll_loss(weights.clamp_min(1e-12).log(), targets)
    error = weights.double() - F.one_hot(targets, weights.shape[-1])
    mse = ((error @ gram) * error).sum(-1).mean().clamp_min(0)
    return ce, mse


@torch.no_grad()
def metrics(weights, targets, gram):
    ce, mse = loss_terms(weights, targets, gram)
    return {"cues": len(targets), "correct": int(weights.argmax(-1).eq(targets).sum()),
            "cross_entropy": ce.item(), "soft_mse": mse.item()}


def train_stage(model, features, targets, experts, initial, schedule, *, steps, step_size):
    """One replay stage. Full-batch Adam restarts when another digit is added."""
    model.train()
    gram = normalized_gram(experts, initial)
    if len(experts) > 1:
        optimizer = torch.optim.Adam(model.parameters(), lr=schedule[0]["lr"])
        for update in range(1, schedule[-1]["end_step"] + 1):
            set_learning_rate(optimizer, update, schedule)
            optimizer.zero_grad(set_to_none=True)
            weights = model.associations(features, experts, steps=steps, step_size=step_size)
            ce, mse = loss_terms(weights, targets, gram)
            (ce + mse).backward()
            optimizer.step()
    with torch.no_grad():
        weights = model.associations(features, experts, steps=steps, step_size=step_size)
        result = metrics(weights, targets, gram)
    if not math.isfinite(result["cross_entropy"] + result["soft_mse"]):
        raise FloatingPointError("Non-finite training loss at the end of this stage")
    return result
