import errno
import json
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path
from unittest.mock import patch

import torch
from torch.utils.data import TensorDataset

from tests.vae_parameter_memory.hopfield import make_retriever
from tests.vae_single_image_memory import train_balanced as trainer


class StageRecoveryTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(91)
        torch.set_num_threads(1)
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    def test_failed_copy_preserves_old_backup_and_removes_partial_file(self):
        src, dst = self.root / "local.pt", self.root / "drive.pt"
        src.write_bytes(b"new")
        dst.write_bytes(b"previous")

        def interrupted(reader, writer, length):
            self.assertNotEqual(Path(writer.name), dst)
            writer.write(reader.read(1))
            raise OSError(errno.EOPNOTSUPP, "Operation not supported")

        with patch.object(trainer.shutil, "copyfileobj", side_effect=interrupted):
            with self.assertRaises(OSError):
                trainer.copy_backup(src, dst)
        self.assertEqual(dst.read_bytes(), b"previous")
        self.assertEqual(set(self.root.iterdir()), {src, dst})
        trainer.copy_backup(src, dst)
        self.assertEqual(dst.read_bytes(), b"new")

    def test_export_retries_only_missing_files_and_preserves_unrelated_runs(self):
        local, drive = self.root / "local", self.root / "drive"
        report = {"stages": [{}] * 10, "best_validation": {"digits_seen": 10}}
        Path(f"{local}_training.json").write_text(json.dumps(report))
        Path(f"{local}{trainer.BEST_SUFFIX}").write_bytes(b"best")
        Path(f"{local}_checkpoint.pt").write_bytes(b"final")
        Path(f"{local}_cue_cache.pt").write_bytes(b"large cache")

        copy = trainer.copy_backup

        def interrupt_final(src, dst):
            if src == Path(f"{local}_checkpoint.pt"):
                raise OSError(errno.EOPNOTSUPP, "Operation not supported")
            copy(src, dst)

        with patch.object(trainer, "copy_backup", side_effect=interrupt_final):
            with self.assertRaises(OSError):
                trainer.export_completed_run(local, drive)
        self.assertEqual(Path(f"{drive}{trainer.BEST_SUFFIX}").read_bytes(), b"best")
        with patch.object(trainer, "copy_backup", wraps=copy) as retry:
            trainer.export_completed_run(local, drive)
            retry.assert_called_once_with(Path(f"{local}_checkpoint.pt"), Path(f"{drive}_checkpoint.pt"))
        self.assertFalse(Path(f"{drive}_cue_cache.pt").exists())
        Path(f"{drive}_checkpoint.pt").write_bytes(b"other run")
        with self.assertRaises(FileExistsError):
            trainer.export_completed_run(local, drive)
        self.assertEqual(Path(f"{drive}_checkpoint.pt").read_bytes(), b"other run")

    def test_two_seed_resume_and_legacy_checkpoint_protection(self):
        prefix = self.root / "previous"
        report = Path(f"{prefix}_training.json")
        report.write_text(json.dumps({"training_config": {"seed_variants": 2}}))
        self.assertEqual(trainer.training_coefficient(2, resume_prefix=prefix), 1.)
        with self.assertRaisesRegex(ValueError, "original MSE coefficient"):
            trainer.training_coefficient(2, .01, resume_prefix=prefix)
        with self.assertRaises(FileExistsError):
            trainer.protect_checkpoints([prefix], .01)
        report.write_text(json.dumps({"training_config": {"mse_coefficient": .01}}))
        self.assertEqual(trainer.training_coefficient(2, resume_prefix=prefix), .01)

        # A legacy backup may contain just one checkpoint and no training JSON.
        for suffix in (trainer.BEST_SUFFIX, "_checkpoint.pt"):
            backup = self.root / suffix[1:5]
            path = Path(f"{backup}{suffix}")
            torch.save({"config": {"seed_variants": 2}, "weights": torch.randn(2)}, path)
            original = path.read_bytes()
            with self.assertRaises(FileExistsError):
                trainer.protect_checkpoints([self.root / "new", backup], .01)
            self.assertEqual(original, path.read_bytes())

    def test_stage_five_resume_reproduces_uninterrupted_history_and_both_projections(self):
        data = TensorDataset(torch.rand(200, 784), torch.arange(10).repeat_interleave(20))
        data.targets = data.tensors[1]
        source = {"experiment": "single_image_5update_v1", "cue_representation": "parameter_delta_v1",
                  "config": {"seed": 42, "batch_size": 16, "lr": 0.001, "feature_size": 8,
                             "association_size": 4, "data_dir": "unused", "train_limit": 20,
                             "hopfield_steps": 4, "hopfield_lr": 0.001},
                  "parameter_count": 16, "initial_vae": {"parameters": torch.randn(16)},
                  "memories": torch.randn(10, 16), "digits": list(range(10)),
                  "hopfield": make_retriever(16, 8, 4).state_dict()}
        torch.save(source, self.root / "source.pt")
        control, local, resumed = [str(self.root / name) for name in ("control", "local", "resumed")]
        args = Namespace(source=str(self.root / "source.pt"), output_prefix=control, backup_prefix=None,
                         images_per_digit=3, validation_per_digit=1, hopfield_steps=None, hopfield_lr=None,
                         projection_mode="separate", save_best_validation=True, log_every=3, threads=1,
                         device="cpu", seed_variants=3, lr_drop_after=2, hopfield_lr_final=0.0003)

        def features(state, dataset, sources, seeds, coordinates, lr, device):
            return torch.randn(len(sources), len(coordinates))

        def interrupt(args, suffix):
            if suffix == "_checkpoint.pt" and len(read_report()["stages"]) == 5:
                raise OSError(errno.EOPNOTSUPP, "Operation not supported")

        def read_report():
            return json.loads(Path(local + "_training.json").read_text())

        with patch.object(trainer, "load_mnist", return_value=data):
            with patch.object(trainer, "features_for_sources", side_effect=features), \
                 patch("tests.vae_single_image_memory.seed_variants.features_for_sources", side_effect=features):
                full = trainer.run(args)
            args.cue_cache = control + "_cue_cache.pt"
            args.seed_cache = control + "_seed_cache.pt"
            args.output_prefix = local
            with patch.object(trainer, "backup", side_effect=interrupt):
                with self.assertRaises(OSError):
                    trainer.run(args)
            self.assertEqual(len(read_report()["stages"]), 5)
            args.resume_prefix = local
            with self.assertRaisesRegex(ValueError, "fresh output"):
                trainer.run(args)
            args.output_prefix = resumed
            result = trainer.run(args)
            self.assertEqual(result["resumed_from"]["global_step"], 16)
            self.assertEqual(result["stages"], full["stages"])
            self.assertEqual(result["best_validation"], full["best_validation"])
            for suffix in (trainer.BEST_SUFFIX, "_checkpoint.pt"):
                expected = torch.load(control + suffix, weights_only=True)
                actual = torch.load(resumed + suffix, weights_only=True)
                for name in ("query_encoder.weight", "key_encoder.weight"):
                    self.assertTrue(torch.equal(expected["hopfield"][name], actual["hopfield"][name]))
            args.hopfield_lr = 0.05
            with self.assertRaisesRegex(ValueError, "configuration"):
                trainer.run(args)
            args.hopfield_lr = None
            report = read_report()
            report["stages"].pop()
            Path(local + "_training.json").write_text(json.dumps(report))
            with self.assertRaisesRegex(ValueError, "matching checkpoint and report"):
                trainer.run(args)
