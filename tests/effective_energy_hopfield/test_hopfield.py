import unittest

import torch

from . import (
    EffectiveEnergyHopfield, association_weights, effective_energy, energy_gradient, hopfield_step,
)


class EffectiveEnergyHopfieldTests(unittest.TestCase):
    def test_energy_gradient_and_deterministic_step(self):
        state = torch.tensor([[0.8, -0.6], [0.2, 0.5]], dtype=torch.float64, requires_grad=True)
        keys = state.new_tensor([[0.5, 0.1], [-0.3, 1.0], [1.0, -0.8]])
        beta = 3.0
        energy = effective_energy(state, keys, beta)
        scores = (state @ keys.T) * beta
        expected = state.square().sum(-1) / 2 - scores.exp().sum(-1).log() / beta
        torch.testing.assert_close(energy, expected)
        gradient, = torch.autograd.grad(energy.sum(), state)
        torch.testing.assert_close(energy_gradient(state, keys, beta), gradient)
        for h in (0.1, 1.0):
            updated = hopfield_step(state, keys, beta, step_size=h)
            torch.testing.assert_close(updated, state - h * gradient)
            self.assertTrue((effective_energy(updated, keys, beta) <= energy + 1e-12).all())
        self.assertTrue(torch.isfinite(effective_energy(1000 * state, keys, 15.0)).all())

    def test_projected_keys_drive_updates_and_full_experts_supply_values(self):
        model = EffectiveEnergyHopfield(cue_size=2, parameter_size=3, association_size=2).double()
        with torch.no_grad():
            model.W_q.weight.copy_(torch.tensor([[1.0, 0.2], [0.0, -0.5]]))
            model.W_k.weight.copy_(torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]))
        cues = torch.tensor([[0.2, 0.5], [-0.1, 0.3]], dtype=torch.float64)
        experts = cues.new_tensor([[0.3, 0.4, 7.0], [0.6, 0.0, -3.0], [-0.5, 1.0, 2.0]])
        state = cues @ model.W_q.weight.T
        keys = experts[:, :2]
        for steps in range(3):
            weights = (15.0 * (state @ keys.T)).softmax(-1)
            output, actual_weights = model(cues, experts, steps=steps, return_associations=True)
            torch.testing.assert_close(actual_weights, weights)
            torch.testing.assert_close(output, weights @ experts)
            torch.testing.assert_close(model(cues[0], experts, steps=steps), output[0])
            state = weights @ keys
        torch.testing.assert_close(model(cues, experts[:1], steps=2), experts[:1].expand(2, -1))

    def test_training_updates_both_matrices_and_keeps_experts_fixed(self):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(7)
            model = EffectiveEnergyHopfield(3, 5, 2).double()
            cues = torch.randn(4, 3, dtype=torch.float64)
            experts = torch.randn(3, 5, dtype=torch.float64, requires_grad=True)
        originals = {name: p.detach().clone() for name, p in model.named_parameters()}
        self.assertEqual(set(originals), {"W_q.weight", "W_k.weight"})
        optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
        output = model(cues, experts, steps=2, step_size=0.25)
        output.square().mean().backward()
        optimizer.step()
        self.assertIsNone(experts.grad)
        for name, p in model.named_parameters():
            self.assertTrue(torch.isfinite(p.grad).all())
            self.assertFalse(torch.equal(p, originals[name]))

    def test_rejects_empty_key_bank_and_invalid_dynamics(self):
        state, keys = torch.ones(2), torch.ones(3, 2)
        with self.assertRaises(ValueError):
            association_weights(state, keys[:0], 15.0)
        with self.assertRaises(ValueError):
            effective_energy(state, keys, 0)
        with self.assertRaises(ValueError):
            hopfield_step(state, keys, 15.0, step_size=float("nan"))
        with self.assertRaises(ValueError):
            EffectiveEnergyHopfield(2, 2)(state, keys, steps=-1)
