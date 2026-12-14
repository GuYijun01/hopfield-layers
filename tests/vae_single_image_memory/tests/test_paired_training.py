import tempfile
import unittest
from argparse import Namespace
from pathlib import Path
from unittest.mock import patch

import torch
from torch.utils.data import TensorDataset

from tests.vae_parameter_memory.hopfield import make_retriever, retriever_from_checkpoint
from tests.vae_parameter_memory.vae import initial_vector
from tests.vae_single_image_memory import seed_variants, train_balanced as trainer


class PairedTrainingTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(73)
        torch.set_num_threads(1)
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.data = TensorDataset(torch.rand(100, 784), torch.arange(10).repeat_interleave(10))
        self.data.targets = self.data.tensors[1]
        torch.save({
            "experiment": "single_image_5update_v1", "cue_representation": "parameter_delta_v1",
            "config": {"seed": 42, "batch_size": 16, "lr": 0.001, "data_dir": "unused",
                       "feature_size": 8, "association_size": 4, "hopfield_steps": 4, "hopfield_lr": 0.0005},
            "parameter_count": 16, "initial_vae": {"parameters": torch.randn(16)},
            "memories": torch.randn(10, 16), "digits": list(range(10)),
            "hopfield": make_retriever(16, 8, 4).state_dict(),
        }, self.root / "source.pt")

    def train(self, name, **options):
        args = Namespace(source=str(self.root / "source.pt"), output_prefix=str(self.root / name),
                         backup_prefix=None, images_per_digit=2, validation_per_digit=1,
                         projection_mode="separate", hopfield_steps=None, hopfield_lr=None,
                         lr_drop_after=2, hopfield_lr_final=0.0003, save_best_validation=True,
                         log_every=2, threads=1, device="cpu", **options)

        def features(initial, dataset, sources, seeds, indices, lr, device):
            generator = torch.Generator().manual_seed(int(seeds[0]))
            return torch.randn(len(sources), len(indices), generator=generator)

        with patch.object(trainer, "load_mnist", return_value=self.data), \
             patch.object(trainer, "features_for_sources", side_effect=features) as base, \
             patch.object(seed_variants, "features_for_sources", side_effect=features) as extra:
            report = trainer.run(args)
        if "cue_cache" in options:
            base.assert_not_called()
        if "seed_cache" in options:
            extra.assert_not_called()
        return report, torch.load(self.root / f"{name}_checkpoint.pt", weights_only=True)

    def test_paired_initialization_is_independent_of_cue_seeds(self):
        one, single = self.train("one")
        self.assertFalse(list(self.root.glob("one_replay*.pt")))
        cache = str(self.root / "one_cue_cache.pt")
        three, multi = self.train("three", projection_seed=42, seed_variants=3, cue_cache=cache)
        other, changed = self.train("other", projection_seed=0, seed_variants=3, cue_cache=cache,
                                    seed_cache=str(self.root / "three_seed_cache.pt"))
        self.assertEqual(one["initial_projection_sha256"], three["initial_projection_sha256"])
        self.assertNotEqual(three["initial_projection_sha256"], other["initial_projection_sha256"])
        self.assertEqual(other["projection_seed"], 0)
        self.assertEqual(changed["config"]["seed"], 42)
        for field in ("cue_features", "cue_source_indices", "cue_seeds", "targets"):
            first = multi[field].view(10, 3, 2, -1)[:, 0].reshape_as(single[field])
            self.assertTrue(torch.equal(first, single[field]))
            self.assertTrue(torch.equal(changed[field], multi[field]))
        for name in ("query_encoder.weight", "key_encoder.weight"):
            self.assertFalse(torch.equal(changed["hopfield"][name], multi["hopfield"][name]))

    def test_final_stage_snapshot_reproduces_both_projections_across_lr_change(self):
        report, final = self.train("pair", projection_seed=17, seed_variants=3, save_replay_step=2)
        trainer.export_completed_run(self.root / "pair", self.root / "export")
        saved = torch.load(self.root / "export_replay_step2.pt", weights_only=True)
        self.assertEqual((saved["step"], saved["global_step"], saved["projection_seed"]), (2, 34, 17))
        model = retriever_from_checkpoint(saved, "cpu")
        optimizer = torch.optim.Adam(model.parameters())
        optimizer.load_state_dict(saved["optimizer"])
        objective = trainer.CompactObjective(model, final["cue_features"], final["targets"],
                                             saved["memories"], initial_vector(saved["initial_vae"]))
        for row in report["stages"][-1]["history"][3:]:
            trainer.set_learning_rate(optimizer, row["step"], saved["lr_schedule"])
            optimizer.zero_grad()
            objective()[0].backward()
            optimizer.step()
            self.assertEqual(objective.metrics(), row["train"])
        for name in ("query_encoder.weight", "key_encoder.weight"):
            self.assertTrue(torch.equal(model.state_dict()[name], final["hopfield"][name]))

    def test_replay_step_must_leave_an_update_to_replay(self):
        for step in (0, 4, 5):
            with self.subTest(step=step), self.assertRaises(ValueError):
                self.train("invalid", save_replay_step=step)
