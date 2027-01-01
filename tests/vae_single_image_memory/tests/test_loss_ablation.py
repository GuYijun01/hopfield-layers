"""Checks for the two-seed softmax loss comparison."""
import contextlib
import io
from types import SimpleNamespace
import unittest

import torch
from torch.nn import functional as F

from tests.vae_parameter_memory.hopfield import make_retriever, retrieve_parameters
from tests.vae_parameter_memory.vae import VAE, initial_vector
from tests.vae_parameter_memory.evaluate import reconstruction_bce
from tests.vae_single_image_memory import train_loss_ablation as trial
from tests.vae_single_image_memory.train_balanced import CompactObjective
from tests.vae_single_image_memory.train_loss_ablation import LossObjective, fresh_model


class LossAblationTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(31)
        self.model = make_retriever(23, 11, 7, beta=15, projection_mode="separate").double()
        self.cues = torch.randn(12, 23, dtype=torch.float64)
        self.features = self.cues[:, self.model.feature_indices]
        self.targets = torch.arange(12) % 4
        self.memories = torch.randn(4, 23, dtype=torch.float64)
        self.initial = torch.randn(23, dtype=torch.float64)
        self.args = (self.model, self.features, self.targets, self.memories, self.initial)

    def test_total_raw_metrics_and_gradients_match_explicit_full_vector_readout(self):
        for coefficient in (1.0, 0.01, 0.0):
            with self.subTest(coefficient=coefficient):
                output, weights = retrieve_parameters(self.model, self.cues, self.memories, self.initial)
                ce = F.nll_loss(weights.clamp_min(1e-12).log(), self.targets)
                mse = F.mse_loss(output, self.memories[self.targets]) / self.memories.var(unbiased=False)
                expected = ce + coefficient * mse if coefficient else ce
                accuracy = (weights.argmax(-1) == self.targets).float().mean()
                objective = LossObjective(*self.args, coefficient=coefficient)
                total, raw_ce, raw_mse, correct = objective()
                torch.testing.assert_close((total, raw_ce, raw_mse, correct), (expected, ce, mse, accuracy),
                                           atol=1e-12, rtol=1e-12)
                metrics = objective.metrics()
                self.assertAlmostEqual(metrics["total_loss"], expected.item(), places=12)
                self.assertAlmostEqual(metrics["association_loss"], ce.item(), places=12)
                self.assertAlmostEqual(metrics["normalized_parameter_mse"], mse.item(), places=12)
                self.assertEqual(metrics["cue_accuracy"], accuracy.item())
                actual_grads = torch.autograd.grad(total, self.model.parameters())
                expected_grads = torch.autograd.grad(expected, self.model.parameters())
                torch.testing.assert_close(actual_grads, expected_grads, atol=1e-10, rtol=1e-10)

    def test_endpoints_match_original_and_ce_only_exactly(self):
        for coefficient, index in ((1.0, 0), (0.0, 1)):
            with self.subTest(coefficient=coefficient):
                original = CompactObjective(*self.args)()[index]
                actual = LossObjective(*self.args, coefficient=coefficient)()[0]
                torch.testing.assert_close(actual, original, atol=0, rtol=0)
                torch.testing.assert_close(torch.autograd.grad(actual, self.model.parameters()),
                                           torch.autograd.grad(original, self.model.parameters()), atol=0, rtol=0)

    def test_invalid_coefficients(self):
        for coefficient in (-0.01, float("inf"), float("nan")):
            with self.subTest(coefficient=coefficient), self.assertRaises(ValueError):
                LossObjective(*self.args, coefficient=coefficient)

    def test_fresh_projections_match_original_seed_sequence_and_keep_coordinates(self):
        saved = self.model.float().state_dict()
        # A different coordinate order makes it possible to detect accidental regeneration.
        saved["feature_indices"] = saved["feature_indices"].flip(0)
        checkpoint = {
            "config": {"seed": 9, "projection_seed": 42, "feature_size": 11, "association_size": 7,
                       "beta": 15, "projection_mode": "separate", "value_projection": "identity",
                       "attention_dropout": 0.0, "seed_variants": 2},
            "parameter_count": 23, "projection_mode": "separate", "value_projection": "identity",
            "seed_variants": 2, "hopfield": saved,
        }
        torch.manual_seed(42)
        VAE()
        expected = make_retriever(23, 11, 7, beta=15, projection_mode="separate")
        for seed in (11, 12):
            torch.manual_seed(seed)
            model = fresh_model(checkpoint)
            self.assertEqual(model.beta, expected.beta)
            self.assertTrue(model.separate_projections)
            self.assertTrue(torch.equal(model.feature_indices, saved["feature_indices"]))
            for name, weight in model.named_parameters():
                self.assertFalse(torch.equal(weight, saved[name]))
                torch.testing.assert_close(weight, expected.state_dict()[name], atol=0, rtol=0)


class PairedReplayTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(22)
        self.state = VAE().state_dict()
        self.initial = initial_vector(self.state)
        self.model = make_retriever(len(self.initial), 11, 7, beta=15., projection_mode="separate")
        self.ck = dict(config=dict(feature_size=11, association_size=7, beta=15., projection_seed=42,
                                   projection_mode="separate"),
                       parameter_count=len(self.initial), digits=[0, 1, 2], initial_vae=self.state,
                       projection_mode="separate", hopfield=self.model.state_dict(),
                       memories=self.initial + .03 * torch.randn(3, len(self.initial)),
                       lr_schedule=trial.learning_rate_schedule(3, .0005, 1, .0003))
        self.report = dict(initial_projection_sha256=trial.projection_hash(fresh_model(self.ck)),
                           stages=[dict(history=[dict(step=i) for i in range(4)]) for _ in range(3)])
        self.banks = {k: dict(features=torch.randn(6, 11), targets=torch.arange(6) % 3,
                              sources=torch.arange(6), seeds=torch.arange(6) + 123)
                      for k in ("train", "validation")}

    def test_independent_replays_and_best_checkpoints(self):
        saved = self.ck["hopfield"]["query_encoder.weight"].clone()
        original = self.ck["memories"].clone()
        trial.check_gradients(self.ck, self.banks["train"], "cpu")
        results = {}
        for coefficient in (1., .01, 0.):
            with contextlib.redirect_stdout(io.StringIO()):
                run = trial.train_model(self.ck, self.report, self.banks, coefficient, "cpu")
            trial.verify_trial(self.ck, self.report, self.banks, coefficient, *run, "cpu")
            best, final, report = run
            self.assertEqual(final["global_step"], 6)
            self.assertGreaterEqual(best["global_step"], 4)
            self.assertNotIn("best_validation", final)
            for row in report["stages"][-1]["history"]:
                metrics = row["train"]
                self.assertAlmostEqual(metrics["total_loss"], metrics["association_loss"] +
                                       coefficient * metrics["normalized_parameter_mse"], places=10)
            results[coefficient] = final["hopfield"]["query_encoder.weight"]
        self.assertTrue(torch.equal(original, self.ck["memories"]))
        self.assertTrue(torch.equal(saved, self.ck["hopfield"]["query_encoder.weight"]))
        self.assertFalse(torch.equal(results[.01], results[0.]))
        self.assertFalse(torch.equal(results[1.], results[.01]))

    def test_soft_scores_match_original_retrieval_and_vae(self):
        bank = self.banks["validation"]
        images = torch.rand(6, 784)
        dataset = SimpleNamespace(images=images, targets=bank["targets"])
        scores = trial.soft_scores(self.ck, bank, dataset, "cpu", batch_size=4)
        cues = torch.zeros(6, len(self.initial))
        cues[:, self.model.feature_indices] = bank["features"]
        params, weights = retrieve_parameters(self.model, cues, self.ck["memories"], self.initial)
        torch.testing.assert_close(scores["confidence"], weights.max(-1).values)
        torch.testing.assert_close(scores["predicted"], weights.argmax(-1))
        nmse = (params - self.ck["memories"][bank["targets"]]).square().mean(-1)
        torch.testing.assert_close(scores["nmse"], nmse / self.ck["memories"].var(unbiased=False))
        expected = torch.tensor([reconstruction_bce(p, x.view(1, -1), "cpu") for p, x in zip(params, images)])
        torch.testing.assert_close(scores["bce"], expected)
