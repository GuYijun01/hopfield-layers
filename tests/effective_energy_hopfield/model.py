"""Trainable cue/key projections and a readout in the original expert parameter space."""

import math

from torch import nn

from .energy import association_weights, hopfield_step


class EffectiveEnergyHopfield(nn.Module):
    """Initialize the state with W_q x, use keys W_k theta, and read out full theta.

    Cues may be individual vectors or batches (..., cue_size). Every cue uses
    the same expert bank (num_experts, parameter_size), supplied by the caller.
    Projections are independent bias-free linear maps into association_size.
    """

    def __init__(self, cue_size, parameter_size, association_size=64, *, beta=15.0):
        super().__init__()
        if min(cue_size, parameter_size, association_size) < 1:
            raise ValueError("cue_size, parameter_size and association_size must be positive")
        if not math.isfinite(beta) or beta <= 0:
            raise ValueError("beta must be finite and positive")
        self.beta = beta
        self.W_q = nn.Linear(cue_size, association_size, bias=False)
        self.W_k = nn.Linear(parameter_size, association_size, bias=False)

    def project(self, cues, experts):
        """Return initial states and keys. The input expert bank is frozen."""
        if experts.ndim != 2 or experts.shape[0] == 0:
            raise ValueError("experts must be a nonempty matrix of flattened parameter vectors")
        return self.W_q(cues), self.W_k(experts.detach())

    def associations(self, cues, experts, *, steps=0, step_size=1.0):
        """Score the initial query or its refined state without expanding expert values."""
        if not isinstance(steps, int) or steps < 0:
            raise ValueError("steps must be a nonnegative integer")
        state, keys = self.project(cues, experts)
        for _ in range(steps):
            state = hopfield_step(state, keys, self.beta, step_size=step_size)
        return association_weights(state, keys, self.beta)

    def forward(self, cues, experts, *, steps=0, step_size=1.0, return_associations=False):
        """Read out sum_u alpha_u(s) theta_u at the final state.

        steps=0 scores the initial query once. Each additional step updates
        the state in key space, then the final softmax supplies readout weights.
        The output shape is (..., parameter_size); weights have shape (..., num_experts).
        """
        weights = self.associations(cues, experts, steps=steps, step_size=step_size)
        retrieved = weights @ experts.detach()
        return (retrieved, weights) if return_associations else retrieved
