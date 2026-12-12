import copy
import json
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path
from unittest.mock import patch

import torch
from torch.nn import functional as F
from torch.utils.data import TensorDataset

from tests.vae_parameter_memory.hopfield import make_retriever, retriever_from_checkpoint, retrieve_parameters
from tests.vae_parameter_memory.vae import VAE
from tests.vae_single_image_memory.balanced_cues import (
    PROFILE, SAMPLING, affine_transforms, augment_image, augmentation_config,
    fit_image_cue, update_indices,
)
from tests.vae_single_image_memory.evaluate import predict_image, validate_checkpoint
from tests.vae_single_image_memory.train_balanced import (
    BEST_SUFFIX, CompactObjective, learning_rate_schedule, run, save_torch, set_learning_rate,
)


class BalancedTrainingTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(31)
        torch.set_num_threads(1)

    def test_geometry_has_sixteen_views_per_family_and_correct_translation_direction(self):
        transforms = affine_transforms()
        self.assertEqual(transforms.shape, (80, 2, 3))
        degrees = torch.atan2(transforms[:16, 1, 0], transforms[:16, 0, 0]).rad2deg()
        self.assertAlmostEqual(float(degrees.min()), -10, places=5)
        self.assertAlmostEqual(float(degrees.max()), 10, places=5)
        for section, axis in ((slice(16, 32), 0), (slice(32, 48), 1), (slice(48, 64), 0)):
            scales = transforms[section, axis, axis].reciprocal()
            self.assertAlmostEqual(float(scales.min()), 0.9, places=6)
            self.assertAlmostEqual(float(scales.max()), 1.1, places=6)
        torch.testing.assert_close(transforms[48:64, 0, 0], transforms[48:64, 1, 1])
        image = torch.zeros(28, 28)
        image[14, 14] = 1
        views = augment_image(image)
        self.assertEqual(views.shape, (80, 784))
        self.assertTrue(((views >= 0) & (views <= 1)).all())
        offsets = torch.cartesian_prod(torch.tensor([-2, -1, 1, 2]), torch.tensor([-2, -1, 1, 2]))
        for view, (dx, dy) in zip(views[64:], offsets):
            row, column = divmod(int(view.argmax()), 28)
            self.assertEqual((row, column), (14 + int(dy), 14 + int(dx)))
            self.assertAlmostEqual(float(view.sum()), 1.0, places=5)

    def test_each_update_gets_a_fresh_permutation(self):
        batches = update_indices(7)
        self.assertEqual(batches.shape, (5, 16))
        generator = torch.Generator().manual_seed(7)
        for batch in batches:
            self.assertEqual(len(batch.unique()), 16)
            torch.testing.assert_close(batch, torch.randperm(80, generator=generator)[:16])
        self.assertLess(len(batches.unique()), 80)  # Across-update repetition is intentional.
        torch.testing.assert_close(batches, update_indices(7))
        self.assertFalse(torch.equal(batches, update_indices(8)))

    def test_five_updates_and_shared_train_test_cue_protocol(self):
        initial = copy.deepcopy(VAE().state_dict())
        image = torch.rand(784)
        original_step = torch.optim.Adam.step
        with patch("torch.optim.Adam.step", autospec=True, side_effect=original_step) as step:
            cue = fit_image_cue(initial, image, 0.001, "cpu", 19)
        self.assertEqual(step.call_count, 5)
        checkpoint = {"experiment": "single_image_5update_v1", "cue_representation": "parameter_delta_v1",
                      "config": {"batch_size": 16, "lr": 0.001}, "initial_vae": initial,
                      "memories": torch.randn(10, 150139), "digits": list(range(10)),
                      "augmentation_profile": PROFILE, "augmentation_config": augmentation_config(),
                      "cue_sampling": SAMPLING}
        _, test_cue, _ = predict_image(image, checkpoint, make_retriever(150139, 32, 8), "cpu", 19)
        torch.testing.assert_close(cue, test_cue, atol=0, rtol=0)

    def test_compact_objective_matches_full_parameter_loss_and_gradients(self):
        memories, initial = torch.randn(4, 23, dtype=torch.float64), torch.randn(23, dtype=torch.float64)
        cues, targets = torch.randn(9, 23, dtype=torch.float64), torch.arange(9) % 4
        for mode in ("shared", "separate"):
            with self.subTest(projection_mode=mode):
                original = make_retriever(23, 11, 7, projection_mode=mode).double()
                compact = copy.deepcopy(original)
                retrieved, weights = retrieve_parameters(original, cues, memories, initial)
                association = F.nll_loss(weights.clamp_min(1e-12).log(), targets)
                parameter = F.mse_loss(retrieved, memories[targets]) / memories.var(unbiased=False).clamp_min(1e-8)
                (association + parameter).backward()
                values = CompactObjective(compact, cues[:, compact.feature_indices], targets, memories, initial)()
                values[0].backward()
                torch.testing.assert_close(values[1], association, atol=1e-12, rtol=1e-12)
                torch.testing.assert_close(values[2], parameter, atol=1e-12, rtol=1e-12)
                for name, parameter in original.named_parameters():
                    torch.testing.assert_close(dict(compact.named_parameters())[name].grad, parameter.grad, atol=1e-10, rtol=1e-10)

    def test_attention_dropout_masks_full_values_and_uses_clean_classification_weights(self):
        memories = torch.randn(4, 23, dtype=torch.float64)
        initial = torch.randn(23, dtype=torch.float64) + 2
        cues, targets = torch.randn(32, 23, dtype=torch.float64), torch.arange(32) % 4
        model = make_retriever(23, 11, 7, projection_mode="separate", attention_dropout=0.1).double()
        reference = copy.deepcopy(model).eval()
        clean_output, clean_weights = retrieve_parameters(reference, cues, memories, initial)
        variance = memories.var(unbiased=False).clamp_min(1e-8)
        association = F.nll_loss(clean_weights.clamp_min(1e-12).log(), targets)

        torch.manual_seed(47)
        masked_weights = F.dropout(clean_weights, p=0.1, training=True)
        self.assertFalse(torch.allclose(masked_weights.sum(-1), clean_weights.sum(-1)))
        expected_output = masked_weights @ memories
        expected_mse = F.mse_loss(expected_output, memories[targets]) / variance
        (association + expected_mse).backward()

        torch.manual_seed(47)
        output, weights = retrieve_parameters(model, cues, memories, initial)
        torch.testing.assert_close(output, expected_output, atol=1e-12, rtol=1e-12)
        torch.testing.assert_close(weights, clean_weights, atol=0, rtol=0)

        objective = CompactObjective(model, cues[:, model.feature_indices], targets, memories, initial)
        torch.manual_seed(47)
        total, compact_association, compact_mse, accuracy = objective()
        total.backward()
        torch.testing.assert_close(compact_association, association, atol=1e-12, rtol=1e-12)
        torch.testing.assert_close(compact_mse, expected_mse, atol=1e-12, rtol=1e-12)
        torch.testing.assert_close(accuracy, (clean_weights.argmax(-1) == targets).float().mean())
        for parameter, expected in zip(model.parameters(), reference.parameters()):
            torch.testing.assert_close(parameter.grad, expected.grad, atol=1e-10, rtol=1e-10)

        rng = torch.random.get_rng_state()
        metrics = objective.metrics()
        torch.testing.assert_close(torch.random.get_rng_state(), rng)
        self.assertTrue(model.training)
        self.assertAlmostEqual(metrics["normalized_parameter_mse"], float(
            F.mse_loss(clean_output.detach(), memories[targets]) / variance), places=12)
        evaluated, _ = retrieve_parameters(model.eval(), cues, memories, initial)
        torch.testing.assert_close(evaluated, clean_output, atol=0, rtol=0)

    def test_exact_300_300_schedule_preserves_adam_moments(self):
        schedule = learning_rate_schedule(600, 0.001, 300, 0.0003)
        parameter = torch.nn.Parameter(torch.tensor([1.0]))
        optimizer = torch.optim.Adam([parameter], lr=0.001)
        rates = []
        moment_ids = None
        for step in range(1, 601):
            rates.append(set_learning_rate(optimizer, step, schedule))
            if step == 301:
                self.assertEqual(int(optimizer.state[parameter]["step"]), 300)
                self.assertEqual(moment_ids, (id(optimizer.state[parameter]["exp_avg"]),
                                               id(optimizer.state[parameter]["exp_avg_sq"])))
            optimizer.zero_grad()
            parameter.square().sum().backward()
            optimizer.step()
            if step == 300:
                moment_ids = (id(optimizer.state[parameter]["exp_avg"]),
                              id(optimizer.state[parameter]["exp_avg_sq"]))
        self.assertEqual(rates, [0.001] * 300 + [0.0003] * 300)
        self.assertEqual(int(optimizer.state[parameter]["step"]), 600)
        for drop_after, final_lr in ((None, 0.0003), (300, None), (0, 0.0003), (600, 0.0003)):
            with self.assertRaises(ValueError):
                learning_rate_schedule(600, 0.001, drop_after, final_lr)

    def test_cache_resume_and_checkpoint_preserve_experts_without_new_output_directories(self):
        data = TensorDataset(torch.rand(200, 784), torch.arange(10).repeat_interleave(20))
        data.targets = data.tensors[1]
        source_checkpoint = {"experiment": "single_image_5update_v1", "cue_representation": "parameter_delta_v1",
            "config": {"seed": 42, "batch_size": 16, "lr": 0.001, "feature_size": 8,
                       "association_size": 4, "data_dir": "unused", "train_limit": 20,
                       "hopfield_steps": 2, "hopfield_lr": 0.001},
            "parameter_count": 16, "initial_vae": {"parameters": torch.randn(16)},
            "memories": torch.randn(10, 16), "digits": list(range(10)),
            "hopfield": make_retriever(16, 8, 4).state_dict()}
        source_coordinates = source_checkpoint["hopfield"]["feature_indices"].flip(0)
        source_checkpoint["hopfield"]["feature_indices"] = source_coordinates

        def fake_features(state, dataset, indices, count, coordinates, lr, device, seed):
            return {"features": torch.randn(count, len(coordinates)), "sources": indices[:count],
                    "seeds": torch.arange(count) + seed}

        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "source.pt"
            torch.save(source_checkpoint, source)
            source_bytes = source.read_bytes()
            args = Namespace(source=str(source), output_prefix=str(Path(directory)/"balanced"),
                             backup_prefix=str(Path(directory)/"backup"), images_per_digit=3,
                             validation_per_digit=1, hopfield_steps=2, hopfield_lr=None,
                             log_every=1, threads=1, device="cpu")
            with patch("tests.vae_single_image_memory.train_balanced.load_mnist", return_value=data), \
                 patch("tests.vae_single_image_memory.train_balanced.cache_features", side_effect=fake_features):
                report = run(args)
            trained = torch.load(args.output_prefix + "_checkpoint.pt", weights_only=True)
            cache = torch.load(args.output_prefix + "_cue_cache.pt", weights_only=True)
            torch.testing.assert_close(trained["memories"], source_checkpoint["memories"], atol=0, rtol=0)
            self.assertEqual(source_bytes, source.read_bytes())
            self.assertEqual(trained["cue_features"].shape, (30, 8))
            self.assertEqual(trained["cue_sampling"], SAMPLING)
            self.assertEqual(report["train_cues"], 30)
            self.assertEqual(report["validation_cues"], 10)
            for row in cache["digits"]:
                self.assertFalse(torch.isin(row["train"]["sources"], row["validation"]["sources"]).any())
            self.assertFalse(any(path.is_dir() for path in Path(directory).iterdir()))
            with patch("tests.vae_single_image_memory.train_balanced.load_mnist", return_value=data), \
                 patch("tests.vae_single_image_memory.train_balanced.cache_features") as regenerate:
                repeated = run(args)
            regenerate.assert_not_called()
            self.assertEqual(report["stages"][-1]["history"], repeated["stages"][-1]["history"])
            # A new schedule reuses the original cache under a separate file prefix.
            original_cache_bytes = Path(args.output_prefix + "_cue_cache.pt").read_bytes()
            args.cue_cache = args.output_prefix + "_cue_cache.pt"
            args.output_prefix += "_scheduled"
            args.backup_prefix += "_scheduled"
            args.hopfield_steps, args.log_every = 6, 5
            args.lr_drop_after, args.hopfield_lr_final = 3, 0.0003
            with patch("tests.vae_single_image_memory.train_balanced.load_mnist", return_value=data), \
                 patch("tests.vae_single_image_memory.train_balanced.cache_features") as regenerate:
                scheduled = run(args)
            regenerate.assert_not_called()
            self.assertEqual(Path(args.cue_cache).read_bytes(), original_cache_bytes)
            for stage in scheduled["stages"][1:]:
                self.assertEqual([row["step"] for row in stage["history"]], [0, 3, 4, 5, 6])
                self.assertEqual([row["lr"] for row in stage["history"]], [0.001, 0.001, 0.0003, 0.0003, 0.0003])
            trained = torch.load(args.output_prefix + "_checkpoint.pt", weights_only=True)
            self.assertEqual(trained["config"]["lr_drop_after"], 3)
            self.assertEqual(trained["lr_schedule"], scheduled["lr_schedule"])
            args.beta = 40.0
            args.attention_dropout = 0.1
            args.projection_mode = "separate"
            args.output_prefix += "_qk"
            args.backup_prefix += "_qk"
            with patch("tests.vae_single_image_memory.train_balanced.load_mnist", return_value=data), \
                 patch("tests.vae_single_image_memory.train_balanced.cache_features") as regenerate:
                separated = run(args)
            regenerate.assert_not_called()
            trained = torch.load(args.output_prefix + "_checkpoint.pt", weights_only=True)
            self.assertEqual(trained["projection_mode"], "separate")
            self.assertEqual(separated["trainable_parameters"], 2 * 8 * 4)
            self.assertEqual(trained["config"]["projection_mode"], "separate")
            self.assertIn("query_encoder.weight", trained["hopfield"])
            self.assertIn("key_encoder.weight", trained["hopfield"])
            self.assertNotIn("encoder.weight", trained["hopfield"])
            loaded = retriever_from_checkpoint(trained, "cpu")
            self.assertEqual(loaded.beta, 40.0)
            self.assertEqual(loaded.attention_dropout, 0.1)
            self.assertEqual(trained["config"]["attention_dropout"], 0.1)
            self.assertEqual(separated["training_config"]["attention_dropout"], 0.1)
            self.assertEqual(retriever_from_checkpoint(source_checkpoint, "cpu").attention_dropout, 0.0)
            torch.testing.assert_close(loaded.feature_indices, source_coordinates)
            self.assertEqual(separated["training_config"]["beta"], 40.0)
            self.assertTrue(loaded.separate_projections)
            self.assertFalse(torch.equal(loaded.query_encoder.weight, loaded.key_encoder.weight))
            torch.testing.assert_close(trained["memories"], source_checkpoint["memories"], atol=0, rtol=0)

    def test_best_validation_selects_only_trained_ten_digit_weights_and_preserves_final(self):
        data = TensorDataset(torch.rand(200, 784), torch.arange(10).repeat_interleave(20))
        data.targets = data.tensors[1]
        source = {
            "experiment": "single_image_5update_v1", "cue_representation": "parameter_delta_v1",
            "config": {"seed": 42, "batch_size": 16, "lr": 0.001, "feature_size": 8,
                       "association_size": 4, "data_dir": "unused", "train_limit": 20,
                       "hopfield_steps": 4, "hopfield_lr": 0.001},
            "parameter_count": 16, "initial_vae": {"parameters": torch.randn(16)},
            "memories": torch.randn(10, 16), "digits": list(range(10)),
            "hopfield": make_retriever(16, 8, 4).state_dict(),
        }

        def features(state, dataset, indices, count, coordinates, lr, device, seed):
            return {"features": torch.randn(count, len(coordinates)), "sources": indices[:count],
                    "seeds": torch.arange(count) + seed}

        states, writes = [], []
        metrics = CompactObjective.metrics

        def scored(obj):
            row = metrics(obj)
            # One validation cue per digit. Earlier stages and step zero beat every eligible score.
            if obj.hopfield.training and len(obj.targets) == len(obj.keys):
                row["cue_accuracy"] = 1.0
                if len(obj.keys) == 10:
                    row["cue_accuracy"] = [1.0, 0.4, 0.8, 0.8, 0.5][len(states)]
                    states.append(copy.deepcopy(obj.hopfield.state_dict()))
            return row

        def save(value, path):
            if path.name.endswith(BEST_SUFFIX):
                writes.append((len(value["digits"]), value["best_validation"]["step"]))
            save_torch(value, path)

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            torch.save(source, root / "source.pt")
            args = Namespace(source=str(root / "source.pt"), output_prefix=str(root / "run"),
                             backup_prefix=str(root / "backup"), images_per_digit=3, validation_per_digit=1,
                             hopfield_steps=None, hopfield_lr=None, projection_mode="separate",
                             save_best_validation=True, log_every=3, threads=1, device="cpu")
            with patch("tests.vae_single_image_memory.train_balanced.load_mnist", return_value=data), \
                 patch("tests.vae_single_image_memory.train_balanced.cache_features", side_effect=features), \
                 patch("tests.vae_single_image_memory.train_balanced.save_torch", side_effect=save), \
                 patch.object(CompactObjective, "metrics", scored):
                report = run(args)
            self.assertEqual(writes, [(10, 1), (10, 2)])
            best_path = root / ("run" + BEST_SUFFIX)
            best = torch.load(best_path, weights_only=True)
            final = torch.load(root / "run_checkpoint.pt", weights_only=True)
            self.assertEqual(best_path.read_bytes(), (root / ("backup" + BEST_SUFFIX)).read_bytes())
            info = best["best_validation"]
            self.assertEqual(info, report["best_validation"])
            self.assertEqual(info, json.loads((root / "run_training.json").read_text())["best_validation"])
            self.assertEqual((info["digits_seen"], info["step"], info["global_step"]), (10, 2, 34))
            self.assertEqual(info["validation"]["cue_accuracy"], 0.8)
            self.assertNotIn("cue_features", best)
            self.assertIn("cue_features", final)
            self.assertNotIn("best_validation", final)
            validate_checkpoint(best)
            restored = retriever_from_checkpoint(best, "cpu").eval()
            for name in ("query_encoder.weight", "key_encoder.weight"):
                torch.testing.assert_close(restored.state_dict()[name], states[2][name], rtol=0, atol=0)
                torch.testing.assert_close(final["hopfield"][name], states[4][name], rtol=0, atol=0)
                self.assertFalse(torch.equal(states[2][name], states[4][name]))
            torch.testing.assert_close(restored.feature_indices, source["hopfield"]["feature_indices"])
            torch.testing.assert_close(best["memories"], source["memories"])
            # The new filename must not overwrite the input if a best checkpoint is reused.
            args.source = str(best_path)
            with self.assertRaisesRegex(ValueError, "preserve the source"):
                run(args)

    def test_width_comparison_scores_each_checkpoint_on_its_paired_cache(self):
        data = TensorDataset(torch.rand(200, 784), torch.arange(10).repeat_interleave(20))
        data.targets = data.tensors[1]
        source_checkpoint = {
            "experiment": "single_image_5update_v1", "cue_representation": "parameter_delta_v1",
            "config": {"seed": 42, "batch_size": 16, "lr": 0.001, "feature_size": 4,
                       "association_size": 3, "data_dir": "unused", "train_limit": 20,
                       "hopfield_steps": 2, "hopfield_lr": 0.0005},
            "parameter_count": 16, "initial_vae": {"parameters": torch.randn(16)},
            "memories": torch.randn(10, 16), "digits": list(range(10)),
            "hopfield": make_retriever(16, 4, 3).state_dict(),
        }

        def fake_features(state, dataset, sources, seeds, coordinates, lr, device):
            return (sources[:, None] * 0.02 + seeds[:, None].remainder(37) * 0.03
                    + coordinates[None, :] * 0.13).sin()

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source.pt"
            torch.save(source_checkpoint, source)
            baseline = Namespace(source=str(source), output_prefix=str(root / "original"),
                                 backup_prefix=None, images_per_digit=3, validation_per_digit=1,
                                 hopfield_steps=None, hopfield_lr=None, log_every=1, threads=1,
                                 device="cpu", seed_variants=3, beta=15.0, projection_mode="separate")
            old_checkpoint = root / "original_checkpoint.pt"
            old_cues = root / "original_cue_cache.pt"
            old_seeds = root / "original_seed_cache.pt"

            with patch("tests.vae_single_image_memory.train_balanced.load_mnist", return_value=data), \
                 patch("tests.vae_single_image_memory.train_balanced.features_for_sources", side_effect=fake_features), \
                 patch("tests.vae_single_image_memory.seed_variants.features_for_sources", side_effect=fake_features):
                old_report = run(baseline)
                protected = {path: path.read_bytes() for path in (old_checkpoint, old_cues, old_seeds)}
                wide = Namespace(**{**vars(baseline), "source": str(old_checkpoint),
                                    "output_prefix": str(root / "wide"), "feature_size": 8,
                                    "reference_cue_cache": str(old_cues), "reference_seed_cache": str(old_seeds)})
                wide_report = run(wide)
                with patch("tests.vae_single_image_memory.train_balanced.features_for_sources") as regenerate_base, \
                     patch("tests.vae_single_image_memory.seed_variants.features_for_sources") as regenerate_seeds:
                    resumed = run(wide)
                regenerate_base.assert_not_called()
                regenerate_seeds.assert_not_called()

            saved = torch.load(root / "wide_checkpoint.pt", weights_only=True)
            self.assertEqual(saved["hopfield"]["query_encoder.weight"].shape, (3, 8))
            self.assertEqual(saved["hopfield"]["key_encoder.weight"].shape, (3, 8))
            torch.testing.assert_close(saved["hopfield"]["feature_indices"], torch.linspace(0, 15, 8).round().long())
            torch.testing.assert_close(saved["memories"], source_checkpoint["memories"])
            self.assertEqual(saved["lr_schedule"], old_report["lr_schedule"])
            self.assertEqual(wide_report["feature_width_comparison"], resumed["feature_width_comparison"])
            for row in wide_report["feature_width_comparison"]:
                split = row["split"]
                self.assertEqual(row["old_feature_size"], 4)
                self.assertEqual(row["new_feature_size"], 8)
                self.assertAlmostEqual(row["old_accuracy_pct"],
                                       100 * old_report["stages"][-1]["history"][-1][split]["cue_accuracy"])
            for path, original_bytes in protected.items():
                self.assertEqual(path.read_bytes(), original_bytes)
