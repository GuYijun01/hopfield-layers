"""Continuous modern Hopfield energy with one shared bank of projected keys."""

import math

import torch


def _logits(state, keys, beta):
    if keys.ndim != 2 or keys.shape[0] == 0:
        raise ValueError("keys must have shape (num_experts, association_size) with at least one expert")
    if state.ndim == 0 or state.shape[-1] != keys.shape[-1]:
        raise ValueError("state and keys must have the same association dimension")
    if not math.isfinite(beta) or beta <= 0:
        raise ValueError("beta must be finite and positive")
    return (state @ keys.T) * beta


def effective_energy(state, keys, beta):
    """E(s) = ||s||²/2 - logsumexp(beta * s @ keys.T)/beta, per state."""
    logits = _logits(state, keys, beta)
    return 0.5 * state.square().sum(dim=-1) - torch.logsumexp(logits, dim=-1) / beta


def association_weights(state, keys, beta):
    """Return one probability per expert for each state (..., association_size)."""
    return _logits(state, keys, beta).softmax(dim=-1)


def energy_gradient(state, keys, beta):
    """Analytical gradient of E with respect to the state, holding keys fixed."""
    return state - association_weights(state, keys, beta) @ keys


def hopfield_step(state, keys, beta, *, step_size=1.0):
    """Take a deterministic gradient step. A unit step returns the weighted mean key."""
    if not math.isfinite(step_size) or step_size <= 0:
        raise ValueError("step_size must be finite and positive")
    mean_key = association_weights(state, keys, beta) @ keys
    return torch.lerp(state, mean_key, step_size)
