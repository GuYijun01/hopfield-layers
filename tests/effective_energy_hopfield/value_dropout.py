"""Effective-energy retrieval with an identity-initialized value projection."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from tests.vae_single_image_memory.train_balanced import set_learning_rate

from .model import EffectiveEnergyHopfield


class ProjectedValueHopfield(EffectiveEnergyHopfield):
    def __init__(self, cue_size, parameter_size, association_size=64, *, beta=15.0,
                 dropout_p=0.2, value_rank=8):
        super().__init__(cue_size, parameter_size, association_size, beta=beta)
        if not 0 <= dropout_p < 1:
            raise ValueError("dropout_p must be in [0, 1)")
        if not isinstance(value_rank, int) or value_rank < 1:
            raise ValueError("value_rank must be a positive integer")
        self.dropout_p = dropout_p
        self.value_rank = value_rank
        self.value_down = nn.Linear(parameter_size, value_rank, bias=False)
        self.value_up = nn.Linear(value_rank, parameter_size)
        nn.init.zeros_(self.value_up.weight)
        nn.init.zeros_(self.value_up.bias)

    def project_values(self, experts):
        """Project the frozen expert bank while keeping its full parameter width."""
        experts = experts.detach()
        return experts + self.value_up(self.value_down(experts))

    def readout_weights(self, weights):
        return F.dropout(weights, p=self.dropout_p, training=self.training)

    def forward(self, cues, experts, *, steps=1, step_size=1.0, return_associations=False):
        weights = self.associations(cues, experts, steps=steps, step_size=step_size)
        retrieved = self.readout_weights(weights) @ self.project_values(experts)
        return (retrieved, weights) if return_associations else retrieved


def projected_parameter_mse(weights, values, targets, experts, scale):
    """Evaluate normalized MSE with a compact absolute-value Gram matrix."""
    bank = torch.cat((values.double(), experts.detach().double()), dim=0)
    gram = (bank @ bank.T) / scale
    labels = F.one_hot(targets, experts.shape[0])
    coefficients = torch.cat((weights.double(), -labels.double()), dim=-1)
    return ((coefficients @ gram) * coefficients).sum(dim=-1).mean().clamp_min(0)


def _loss_terms(model, weights, targets, experts, scale):
    ce = F.nll_loss(weights.clamp_min(1e-12).log(), targets)
    mse = projected_parameter_mse(
        model.readout_weights(weights), model.project_values(experts), targets, experts, scale)
    return ce, mse


def train_projected_stage(model, features, targets, experts, schedule):
    """Train one replay stage and report deterministic metrics on its active cues."""
    model.train()
    scale = experts.detach().var(unbiased=False).clamp_min(1e-8).double() * experts.shape[-1]
    if len(experts) > 1:
        optimizer = torch.optim.Adam(model.parameters(), lr=schedule[0]["lr"])
        for update in range(1, schedule[-1]["end_step"] + 1):
            set_learning_rate(optimizer, update, schedule)
            optimizer.zero_grad(set_to_none=True)
            weights = model.associations(features, experts, steps=1)
            ce, mse = _loss_terms(model, weights, targets, experts, scale)
            (ce + mse).backward()
            optimizer.step()

    model.eval()
    with torch.no_grad():
        weights = model.associations(features, experts, steps=1)
        ce, mse = _loss_terms(model, weights, targets, experts, scale)
    if not math.isfinite(ce.item() + mse.item()):
        raise FloatingPointError("Non-finite training loss at the end of this stage")
    return {"cues": len(targets), "correct": int(weights.argmax(-1).eq(targets).sum()),
            "cross_entropy": ce.item(), "soft_mse": mse.item()}
