"""Matched two-seed cue widths for compare_cue_widths.ipynb."""
import hashlib
import json
from pathlib import Path
from time import perf_counter

import torch

from . import train_loss_ablation as ab
from .balanced_cues import fit_image_cue
from .evaluate import validate_checkpoint
from .train_balanced import copy_backup, save_torch
from tests.vae_parameter_memory.hopfield import make_retriever
from tests.vae_parameter_memory.vae import initial_vector


PARAMETERS = 150_139
WIDTHS = (16_384, round(.15 * PARAMETERS), round(.20 * PARAMETERS))
COEFFICIENT = .01
CONTROL_REVISION = "cda8e5bdc9c4b8d64d207de366be35314c5920b3"
SUFFIXES = (ab.BEST_SUFFIX, "_final_inference.pt", "_training.json")


def _control_files(folder, study_id):
    """Match a completed coefficient trial to its original paired study."""
    ab.require(not study_id or study_id.isalnum(), "Use the original alphanumeric study ID")
    prefix, suffix = "balanced80_2vs3_", "_init42_seeds2_training.json"
    for path in sorted(folder.glob(prefix + (study_id or "*") + suffix), reverse=True):
        report = json.loads(path.read_text())
        if report.get("best_validation", {}).get("global_step") != 5061:
            continue
        stem = report["audit"]["saved_prefix"]
        ab.require(Path(stem).name == stem, "Unexpected checkpoint prefix")
        run = folder / "loss_ablation" / stem / CONTROL_REVISION[:12]
        files = [run / ("lambda_0p01" + ending) for ending in SUFFIXES]
        if all(p.is_file() for p in files):
            return path.name[len(prefix):-len(suffix)], files
    raise FileNotFoundError(f"No complete λ = 0.01 run in {folder}/loss_ablation. "
                            "Check the study ID and the output from compare_loss_coefficients.ipynb.")


def load_control(folder, study_id, device):
    """Use λ=1 only for the original pairing audit. Return the selected λ=0.01 model."""
    study_id, files = _control_files(Path(folder), study_id)
    source, original, banks = ab.load_reference(folder, study_id)
    audit = original["audit"]
    report = json.loads(files[2].read_text())
    ab.require(report["revision"] == CONTROL_REVISION and report["reference"] == audit["saved_prefix"]
               and report["projection_seed"] == 42 and report["seed_variants"] == 2
               and all(report["cue_hashes"][k] == audit["context"][k]
                       for k in ("training", "validation", "heldout")), "Control and paired study differ")
    best, final = map(ab.load_pt, files[:2])
    validate_checkpoint(best)
    ab.require(best["parameter_count"] == PARAMETERS and best["global_step"] ==
               report["best_validation"]["global_step"] == 5348
               and abs(report["best_validation"]["validation"]["cue_accuracy"] - .877) < 1e-6
               and abs(report["stages"][-1]["history"][-1]["validation"]["cue_accuracy"] - .875) < 1e-6,
               "Expected the saved 16,384-coordinate λ = 0.01 control at update 5,348")
    ab.verify_trial(source, original, banks, COEFFICIENT, best, final, report, device)
    ab.check_score(best, banks["train"], .9818, device)
    ab.check_score(best, banks["heldout_seed"], .8844, device)
    return best, report, banks


def width_template(reference, width):
    """Use the layer's own coordinate rule. Fitted control weights never initialize a trial."""
    cfg = reference["config"]
    ab.require(width in WIDTHS and reference["parameter_count"] == PARAMETERS
               and cfg["feature_size"] == WIDTHS[0] and cfg["seed_variants"] == 2
               and reference["mse_coefficient"] == cfg["mse_coefficient"] == COEFFICIENT,
               "Expected the 16,384-coordinate two-seed λ = 0.01 reference and a study width")
    with torch.random.fork_rng(devices=[]):
        layer = make_retriever(PARAMETERS, width, cfg["association_size"], beta=cfg["beta"],
                               projection_mode="separate", value_projection="identity")
    if width == WIDTHS[0]:
        ab.require(torch.equal(reference["hopfield"]["feature_indices"], layer.feature_indices),
                   "The reference uses a different coordinate grid")
    # ab.fresh_model replays seed 42 and takes only the indices from this template.
    return dict(reference, config=dict(cfg, feature_size=width),
                hopfield={"feature_indices": layer.feature_indices},
                common_heldout_variant=4)


def _digest(tensor):
    return hashlib.sha256(tensor.contiguous().numpy()).hexdigest()


def _replay(reference, part, dataset, indices, device):
    """One five-update VAE per episode. Extract all three grids from that same delta."""
    data = torch.empty((len(part["sources"]), len(indices)), device=device)
    for i, (source, seed) in enumerate(zip(part["sources"].tolist(), part["seeds"].tolist())):
        delta = fit_image_cue(reference["initial_vae"], dataset[source][0],
                              reference["config"]["lr"], device, seed)
        torch.index_select(delta, 0, indices, out=data[i])
    control, *wider = data.cpu().split(WIDTHS, dim=1)
    error = (control - part["features"]).abs().max().item()
    ab.require(torch.allclose(control, part["features"], rtol=1.3e-6, atol=1e-5),
               f"Cue replay differs from the original cache (max absolute error {error:.3g}). "
               "Use the original Colab GPU and PyTorch runtime and check the MNIST source data.")
    # Each shard stores only the two new feature matrices, without the control's storage.
    return {w: block.clone() for w, block in zip(WIDTHS[1:], wider)}, error


def prepare_banks(reference, banks, dataset, cache_dir, device, chunk_size=250):
    """Resume at shard boundaries, checking the original episode order and cached values."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    indices = torch.cat([width_template(reference, w)["hopfield"]["feature_indices"] for w in WIDTHS])
    recipe = dict(initial=_digest(initial_vector(reference["initial_vae"])), lr=reference["config"]["lr"],
                  indices=_digest(indices), widths=WIDTHS)
    indices = indices.to(device)
    result = {WIDTHS[0]: banks, **{w: {} for w in WIDTHS[1:]}}
    for split, bank in banks.items():
        count = len(bank["sources"])
        ab.require(torch.equal(dataset.targets[bank["sources"]], bank["targets"]),
                   f"MNIST labels differ for {split}")
        for width in WIDTHS[1:]:
            result[width][split] = dict(bank, features=torch.empty(count, width))
        for start in range(0, count, chunk_size):
            end = min(count, start + chunk_size)
            part = {k: v[start:end] for k, v in bank.items()}
            path = cache_dir / f"{split}_{start}_{end}.pt"
            signature = dict(recipe, original=ab.bank_hash(part))
            if path.exists():
                shard = ab.load_pt(path)
                ab.require(shard["recipe"] == signature, f"Different reference inputs for {path}")
                blocks, error = shard["features"], shard["max_abs_error"]
                ab.require(all(blocks[w].shape == (end - start, w) and blocks[w].dtype == torch.float32
                               and _digest(blocks[w]) == shard["hashes"][w] for w in WIDTHS[1:]),
                           f"Damaged cue shard {path}")
                action = "restored"
            else:
                blocks, error = _replay(reference, part, dataset, indices, device)
                ab.require(all(torch.isfinite(b).all() for b in blocks.values()), "Non-finite cue")
                hashes = {w: _digest(b) for w, b in blocks.items()}
                save_torch(dict(recipe=signature, features=blocks, hashes=hashes, max_abs_error=error), path)
                action = "generated"
            for width in WIDTHS[1:]:
                result[width][split]["features"][start:end].copy_(blocks[width])
            print(f"{split} · {action} {end:,}/{count:,} · max control error {error:.3g}", flush=True)
    return result


def train_width(reference, control_report, width, banks, run_dir, local, revision, hardware, device):
    """Reuse the coefficient experiment's trainer, including its validation selection rule."""
    ab.require(width in WIDTHS[1:], "The control must be restored, never retrained")
    template = width_template(reference, width)
    # Projection shape changes with width, so the expected seed-42 hash changes too.
    model = ab.fresh_model(template)
    source = dict(control_report, initial_projection_sha256=ab.projection_hash(model))
    settings = dict(revision=revision, reference=control_report["reference"],
                    control_revision=control_report["revision"], feature_size=width,
                    trainable_parameters=sum(p.numel() for p in model.parameters()),
                    common_heldout_variant=4,
                    cue_hashes={split: ab.bank_hash(bank) for split, bank in banks.items()})
    del model
    run_dir.mkdir(parents=True, exist_ok=True)
    files = [run_dir / f"width_{width}{suffix}" for suffix in SUFFIXES]
    staging = local / run_dir.parent.name / revision[:12]
    staging.mkdir(parents=True, exist_ok=True)
    staged = [staging / p.name for p in files]

    def verify(best, final, report):
        ab.require(all(report[k] == value for k, value in settings.items()),
                   f"Saved width {width} and current trial inputs differ")
        ab.verify_trial(template, source, banks, COEFFICIENT, best, final, report, device)

    if not files[2].is_file():
        if not staged[2].is_file():
            print(f"Training {width:,} coordinates · {settings['trainable_parameters']:,} Q + K weights")
            cuda = torch.device(device).type == "cuda"
            if cuda:
                torch.cuda.synchronize(device)
                torch.cuda.reset_peak_memory_stats(device)
            start = perf_counter()
            best, final, report = ab.train_model(template, source, banks, COEFFICIENT, device)
            if cuda:
                torch.cuda.synchronize(device)
            report.update(settings, environment=hardware, training_seconds=perf_counter() - start,
                          peak_cuda_mib=torch.cuda.max_memory_allocated(device) / 2**20 if cuda else None)
            verify(best, final, report)
            save_torch(best, staged[0])
            save_torch(final, staged[1])
            temp = staged[2].with_suffix(".tmp")
            temp.write_text(json.dumps(report, indent=2, allow_nan=False))
            temp.replace(staged[2])
        else:
            verify(ab.load_pt(staged[0]), ab.load_pt(staged[1]), json.loads(staged[2].read_text()))
        # Copy the completion report last. A failed Drive export can retry without training.
        for src, dst in zip(staged, files):
            copy_backup(src, dst)
    else:
        print(f"Restoring saved trial for {width:,} coordinates")

    best, final = map(ab.load_pt, files[:2])
    report = json.loads(files[2].read_text())
    verify(best, final, report)
    selected = report["best_validation"]
    print(f"{width:,} · selected update {selected['global_step']:,} · "
          f"validation {selected['validation']['cue_accuracy']:.2%}")
    return best, report
