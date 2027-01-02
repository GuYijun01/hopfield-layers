"""Paired two-seed cue replay and projection width checks."""
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from tests.vae_parameter_memory.data import MNISTTensors
from tests.vae_parameter_memory.hopfield import make_retriever
from tests.vae_parameter_memory.vae import VAE, initial_vector
from tests.vae_single_image_memory import train_cue_widths as w


class CueWidthTests(unittest.TestCase):
    def setUp(self):
        state = VAE().state_dict()
        size = len(initial_vector(state))
        model = make_retriever(size, 16384, 64, beta=15, projection_mode="separate")
        config = dict(lr=.001, feature_size=16384, projection_seed=42, association_size=64, beta=15,
                      mse_coefficient=.01, seed_variants=2, projection_mode="separate",
                      value_projection="identity", attention_dropout=0.)
        self.reference = dict(config=config, initial_vae=state, parameter_count=size,
                              memories=torch.randn(10, size), digits=list(range(10)),
                              hopfield=model.state_dict(), projection_mode="separate",
                              value_projection="identity", mse_coefficient=.01, seed_variants=2)
        data = torch.arange(4, dtype=torch.uint8)[:, None].expand(-1, 784)
        self.dataset = MNISTTensors(SimpleNamespace(data=data, targets=torch.tensor([1, 0, 0, 1])))
        self.coordinates = torch.arange(size, dtype=torch.float32) / size

    def test_only_width_changes_in_seeded_projection_setup(self):
        self.assertEqual(w.WIDTHS, (16384, 22521, 30028))
        original = self.reference["config"].copy()
        saved = {k: v.clone() for k, v in self.reference["hopfield"].items()}
        for width in w.WIDTHS[1:]:
            template = w.width_template(self.reference, width)
            self.assertEqual(template["config"], dict(original, feature_size=width))
            model = w.ab.fresh_model(template)
            expected = make_retriever(150139, width, 64, beta=15, projection_mode="separate")
            self.assertTrue(torch.equal(model.feature_indices, expected.feature_indices))
            self.assertEqual([tuple(p.shape) for p in model.parameters()], [(64, width)] * 2)
        self.assertEqual(self.reference["config"], original)
        torch.testing.assert_close(self.reference["hopfield"], saved, atol=0, rtol=0)

    def delta(self, source, seed):
        return self.coordinates + self.dataset.images[source, 0] + seed / 1e8

    def banks(self):
        def bank(sources, seeds):
            cues = torch.stack([self.delta(i, s) for i, s in zip(sources, seeds)])
            return dict(features=cues[:, self.reference["hopfield"]["feature_indices"]],
                        targets=self.dataset.targets[sources], sources=torch.tensor(sources),
                        seeds=torch.tensor(seeds))
        return dict(train=bank([2, 2, 0, 0], [10, 10000010, 20, 10000020]),
                    validation=bank([1, 3], [30, 40]), heldout_seed=bank([2, 0], [30000010, 30000020]))

    def test_one_fit_per_episode_across_both_widths_and_cached_resume(self):
        banks = self.banks()
        hashes = {split: w.ab.bank_hash(bank) for split, bank in banks.items()}

        def fit(initial, image, lr, device, seed):
            self.assertEqual(lr, self.reference["config"]["lr"])
            return self.coordinates + image[0] + seed / 1e8

        with tempfile.TemporaryDirectory() as root, patch.object(w, "fit_image_cue", side_effect=fit) as mock:
            args = (self.reference, banks, self.dataset, Path(root), "cpu")
            first = w.prepare_banks(*args, chunk_size=3)
            self.assertEqual(mock.call_count, 8)
            mock.reset_mock()
            resumed = w.prepare_banks(*args, chunk_size=3)
            mock.assert_not_called()
            for width in w.WIDTHS:
                indices = torch.linspace(0, 150138, width).round().long()
                for split, bank in banks.items():
                    full = torch.stack([self.delta(i, s) for i, s in
                                        zip(bank["sources"].tolist(), bank["seeds"].tolist())])
                    expected = dict(bank, features=full[:, indices])
                    for result in (first, resumed):
                        torch.testing.assert_close(result[width][split], expected, atol=0, rtol=0)
        self.assertEqual({k: w.ab.bank_hash(v) for k, v in banks.items()}, hashes)

    def test_replay_must_reproduce_the_original_feature_slice(self):
        with tempfile.TemporaryDirectory() as root, patch.object(w, "fit_image_cue", return_value=self.coordinates):
            with self.assertRaises(ValueError):
                w.prepare_banks(self.reference, self.banks(), self.dataset, Path(root), "cpu")

    def test_changed_cue_or_damaged_cache_cannot_be_reused(self):
        with tempfile.TemporaryDirectory() as root:
            banks = self.banks()
            args = (self.reference, banks, self.dataset, Path(root), "cpu")
            with patch.object(w, "fit_image_cue", side_effect=lambda state, image, lr, device, seed:
                              self.coordinates + image[0] + seed / 1e8):
                w.prepare_banks(*args)
            banks["train"]["seeds"][0] += 1
            with self.assertRaisesRegex(ValueError, "Different reference"):
                w.prepare_banks(*args)
            banks["train"]["seeds"][0] -= 1
            path = next(Path(root).glob("train_*.pt"))
            shard = w.ab.load_pt(path)
            shard["features"][22521][0, 1] += 1
            torch.save(shard, path)
            with self.assertRaisesRegex(ValueError, "Damaged cue"):
                w.prepare_banks(*args)

    def test_train_save_and_restore_same_coefficient_and_selected_weights(self):
        self.reference.update(digits=[0, 1], memories=self.reference["memories"][:2],
                              lr_schedule=w.ab.learning_rate_schedule(2, .0005, 1, .0003))
        report = dict(reference="paired", revision=w.CONTROL_REVISION,
                      stages=[dict(history=[dict(step=s) for s in range(3)]) for _ in range(2)])
        width = w.WIDTHS[2]
        banks = self.banks()
        for bank in banks.values():
            bank["features"] = torch.randn(len(bank["targets"]), width)
        with tempfile.TemporaryDirectory() as root:
            args = (self.reference, report, width, banks, Path(root) / "paired" / "trial",
                    Path(root) / "local", "trial", {}, "cpu")
            best, result = w.train_width(*args)
            self.assertEqual(result["trainable_parameters"], 3843584)
            self.assertEqual(result["common_heldout_variant"], 4)
            self.assertEqual(best["config"], dict(self.reference["config"], feature_size=width))
            for point in result["stages"][-1]["history"]:
                m = point["train"]
                self.assertAlmostEqual(m["total_loss"], m["association_loss"] +
                                       .01 * m["normalized_parameter_mse"])
            with patch.object(w.ab, "train_model", side_effect=AssertionError("retrained")):
                restored, saved = w.train_width(*args)
                self.assertEqual(result, saved)
                torch.testing.assert_close(best["hopfield"], restored["hopfield"], atol=0, rtol=0)
                banks["heldout_seed"]["seeds"][0] += 1
                with self.assertRaisesRegex(ValueError, "inputs differ"):
                    w.train_width(*args)
