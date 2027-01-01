"""Larger image-cue training with balanced transforms and per-update resampling.

Outputs are named using a file prefix in an existing directory. No experiment
directories are created. Expert VAEs and the full-batch Hopfield objective are
reused; selected cue coordinates and a small memory Gram matrix bound memory.
"""
import argparse
import copy
import filecmp
import hashlib
import json
import math
from pathlib import Path
import shutil
import tempfile

import torch
from torch.nn import functional as F

from .balanced_cues import PROFILE, SAMPLING, augmentation_config
from .evaluate import validate_checkpoint
from .seed_variants import SEED_STRIDE, assemble_cue_banks, features_for_sources, load_banks, prepare_seed_variants
from tests.vae_parameter_memory.data import digit_split, load_mnist
from tests.vae_parameter_memory.hopfield import (
    checkpoint_projection_mode, checkpoint_value_config, make_retriever, retriever_from_checkpoint,
)
from tests.vae_parameter_memory.vae import VAE, initial_vector


BEST_SUFFIX = "_best_validation_checkpoint.pt"
TWO_SEED_MSE_COEFFICIENT = 0.01


def output_file(prefix, suffix):
    path = Path(str(prefix) + suffix)
    if not path.parent.is_dir():
        raise ValueError(f"Output directory must already exist: {path.parent}")
    return path


def save_torch(value, path):
    # Use a Python file handle instead of PyTorch's native filename opener.
    temporary = path.with_name(path.name + ".tmp")
    try:
        with temporary.open("wb") as handle:
            torch.save(value, handle)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def copy_backup(src, dst):
    # Drive may reject reopening a large, still-syncing file for truncation.
    # Stage a fresh file in the destination directory and keep the last good
    # backup intact until the entire copy has been closed successfully.
    temp = tempfile.NamedTemporaryFile(dir=dst.parent, suffix=".tmp", delete=False)
    try:
        with temp, src.open("rb") as reader:
            shutil.copyfileobj(reader, temp, length=8 * 1024 * 1024)
        Path(temp.name).replace(dst)
    finally:
        Path(temp.name).unlink(missing_ok=True)


def backup(args, suffix):
    if args.backup_prefix:
        copy_backup(output_file(args.output_prefix, suffix), output_file(args.backup_prefix, suffix))


def export_completed_run(local_prefix, saved_prefix):
    """Export the two checkpoints and report once. A failed upload can be retried independently."""
    report = json.loads(output_file(local_prefix, "_training.json").read_text())
    if len(report["stages"]) != 10 or report.get("best_validation", {}).get("digits_seen") != 10:
        raise ValueError("Expected a completed ten-digit run with best-validation selection")
    for suffix in (BEST_SUFFIX, "_training.json", "_checkpoint.pt"):
        src, dst = output_file(local_prefix, suffix), output_file(saved_prefix, suffix)
        if dst.exists():
            if not filecmp.cmp(src, dst, shallow=False):
                raise FileExistsError(f"Choose a new export prefix to preserve {dst}")
            continue
        copy_backup(src, dst)
        print(f"Saved {dst}", flush=True)


def saved_coefficient(record):
    """Read a checkpoint or training report, including records predating λ metadata."""
    config = record.get("training_config", record.get("config", {}))
    coefficient = record.get("mse_coefficient", config.get("mse_coefficient", 1.0))
    if config.get("mse_coefficient", coefficient) != coefficient:
        raise ValueError("Inconsistent saved MSE coefficients")
    return coefficient


def training_coefficient(seed_variants, requested=None, resume_prefix=None):
    """New two-seed runs use the selected loss. Pre-coefficient runs used λ = 1."""
    if resume_prefix:
        previous = json.loads(output_file(resume_prefix, "_training.json").read_text())
        saved = saved_coefficient(previous)
        if requested is not None and requested != saved:
            raise ValueError("Resume must keep the original MSE coefficient")
        requested = saved
    if requested is None:
        return TWO_SEED_MSE_COEFFICIENT if seed_variants == 2 else 1.0
    if not math.isfinite(requested) or requested < 0:
        raise ValueError("The MSE coefficient must be finite and nonnegative")
    return requested


def protect_checkpoints(prefixes, coefficient):
    """Guard both local and backup prefixes before any cache or checkpoint writes."""
    for prefix in prefixes:
        report = output_file(prefix, "_training.json")
        if report.is_file():
            prior = json.loads(report.read_text())
            saved = saved_coefficient(prior)
            if saved != coefficient:
                raise FileExistsError(f"Choose a fresh output prefix to preserve the λ={saved:g} run at {prefix}")
        for suffix in ("_checkpoint.pt", BEST_SUFFIX):
            path = output_file(prefix, suffix)
            if path.is_file():
                ck = torch.load(path, map_location="meta", weights_only=True, mmap=True)
                saved = saved_coefficient(ck)
                if saved != coefficient:
                    raise FileExistsError(f"Choose a fresh output prefix to preserve {path}")


def restore_completed_stage(prefix, expected, train_bank, hopfield, report):
    """Restore a complete pre-selection stage. Each new stage creates a fresh Adam."""
    state = torch.load(output_file(prefix, "_checkpoint.pt"), map_location="cpu", weights_only=True)
    previous = json.loads(output_file(prefix, "_training.json").read_text())
    validate_checkpoint(state)
    stages = previous["stages"]
    completed = len(stages)
    steps = expected["config"]["hopfield_steps"]
    if (not 1 <= completed < 10 or state["digits"] != list(range(completed))
            or any(stage["digits_seen"] != digit or stage["steps"] != steps
                   or stage["history"][-1]["step"] != steps for digit, stage in enumerate(stages, 1))):
        raise ValueError("Resume needs a matching checkpoint and report from a completed stage 1–9")
    # A legacy snapshot can only continue with its original unit coefficient.
    state["config"].setdefault("mse_coefficient", 1.0)
    previous["training_config"].setdefault("mse_coefficient", 1.0)
    if (saved_coefficient(state) != expected["mse_coefficient"]
            or state["config"] != expected["config"] or previous["lr_schedule"] != report["lr_schedule"]
            or previous["training_config"] != report["training_config"]
            or previous["config"]["device"] != report["config"]["device"]):
        raise ValueError("Resume must use the same training configuration, schedule and device")
    if (not torch.equal(state["memories"], expected["memories"])
            or not torch.equal(initial_vector(state["initial_vae"]), initial_vector(expected["initial_vae"]))
            or not torch.equal(state["hopfield"]["feature_indices"], expected["hopfield"]["feature_indices"])):
        raise ValueError("Resume expert bank, VAE initialization or coordinates differ")
    # assemble_cue_banks puts all realizations of each digit together in digit order.
    rows = int((train_bank["targets"] < completed).sum())
    for saved, field in (("cue_features", "features"), ("targets", "targets"),
                         ("cue_source_indices", "sources"), ("cue_seeds", "seeds")):
        if not torch.equal(state[saved], train_bank[field][:rows]):
            raise ValueError(f"Resume training {field} differ from the selected cache")
    hopfield.load_state_dict(state["hopfield"])
    report["stages"] = stages
    report["resumed_from"] = {"prefix": str(prefix), "digits_seen": completed,
                              "global_step": (completed - 1) * steps}
    return completed


def learning_rate_schedule(steps, initial_lr, drop_after=None, final_lr=None):
    """Inclusive optimizer-step ranges; update drop_after+1 uses the new rate."""
    if steps < 1 or initial_lr <= 0:
        raise ValueError("Optimizer steps and initial learning rate must be positive")
    if (drop_after is None) != (final_lr is None):
        raise ValueError("Provide both --lr-drop-after and --hopfield-lr-final")
    if drop_after is None:
        return [{"start_step": 1, "end_step": steps, "lr": initial_lr}]
    if not 1 <= drop_after < steps or final_lr <= 0:
        raise ValueError("LR drop must occur between updates 1 and steps-1; final rate must be positive")
    return [{"start_step": 1, "end_step": drop_after, "lr": initial_lr},
            {"start_step": drop_after + 1, "end_step": steps, "lr": final_lr}]


def set_learning_rate(optimizer, step, schedule):
    """Change parameter-group rates in place, preserving all Adam moments."""
    phase = next(phase for phase in schedule if phase["start_step"] <= step <= phase["end_step"])
    for group in optimizer.param_groups:
        group["lr"] = phase["lr"]
    return phase["lr"]


def cache_features(initial_state, dataset, indices, count, feature_indices, lr, device, seed):
    if count < 1 or count > len(indices):
        raise ValueError(f"Requested {count} source images, but the split contains {len(indices)}")
    order = torch.randperm(len(indices), generator=torch.Generator().manual_seed(seed))
    sources = indices[order[:count]]
    seeds = torch.arange(count, dtype=torch.long) + seed
    features = features_for_sources(initial_state, dataset, sources, seeds, feature_indices, lr, device)
    return {"features": features, "sources": sources.cpu(), "seeds": seeds}


class CompactObjective:
    """Same cosine association and full-parameter MSE, without NxD retrieval.

    With memory rows M, readout weights a and one-hot targets y, the
    squared error is (a-y) (M M^T / D) (a-y)^T. Unit-sum readouts can
    use memory deltas in place of M. Dropout requires absolute memories.
    The Gram matrices use float64 to limit cancellation near exact recall.
    """
    def __init__(self, hopfield, features, targets, memories, initial, *, coefficient=1.0):
        if not math.isfinite(coefficient) or coefficient < 0:
            raise ValueError("The MSE coefficient must be finite and nonnegative")
        self.coefficient = coefficient
        self.hopfield, self.targets = hopfield, targets
        deltas = memories - initial
        keys = deltas.index_select(-1, hopfield.feature_indices)
        center = keys.mean(0, keepdim=True)
        scale = keys.std(0, keepdim=True, unbiased=False).clamp_min(1e-3)
        self.queries = (features - center) / scale
        self.keys = (keys - center) / scale
        self.gram = deltas.double() @ deltas.double().T / memories.shape[-1]
        self.variance = memories.var(unbiased=False).clamp_min(1e-8).double()
        self.one_hot = F.one_hot(targets, len(memories))
        self.memories = memories.double()
        self.target_norms = self.memories.square().mean(-1)
        self.absolute_gram = None
        if hopfield.attention_dropout and hopfield.value_projection is None:
            self.absolute_gram = self.memories @ self.memories.T / memories.shape[-1]

    def associations(self):
        queries = F.normalize(self.hopfield.project_queries(self.queries), dim=-1)
        keys = F.normalize(self.hopfield.project_keys(self.keys), dim=-1)
        return (self.hopfield.beta * (queries @ keys.T)).softmax(-1)

    def __call__(self, *, apply_dropout=True):
        weights = self.associations()
        association = F.nll_loss(weights.clamp_min(1e-12).log(), self.targets)
        masking = apply_dropout and self.hopfield.training and self.hopfield.attention_dropout > 0
        readout_weights = self.hopfield.readout_weights(weights) if masking else weights
        if self.hopfield.value_projection is None:
            error = readout_weights.double() - self.one_hot
            gram = self.absolute_gram if masking else self.gram
            parameter = ((error @ gram) * error).sum(-1).mean().clamp_min(0) / self.variance
        else:
            # Linear reversal commutes with weighted retrieval. Decode the small
            # expert bank, then compute exact full-parameter loss using Gram terms.
            # This keeps the actual Wv/inverse path in autograd without BxD outputs.
            decoded = self.hopfield.value_projection.round_trip(self.memories)
            gram = decoded @ decoded.T / decoded.shape[-1]
            cross = decoded @ self.memories.T / decoded.shape[-1]
            coefficients = readout_weights.double()
            per_cue = ((coefficients @ gram) * coefficients).sum(-1)
            per_cue -= 2 * (coefficients * cross[:, self.targets].T).sum(-1)
            per_cue += self.target_norms[self.targets]
            parameter = per_cue.mean().clamp_min(0) / self.variance
        accuracy = (weights.argmax(-1) == self.targets).float().mean()
        total = association if self.coefficient == 0 else association + self.coefficient * parameter
        return total, association, parameter, accuracy

    @torch.no_grad()
    def metrics(self):
        return dict(zip(("total_loss", "association_loss", "normalized_parameter_mse", "cue_accuracy"),
                        [float(value) for value in self(apply_dropout=False)]))


def run(args):
    source = Path(args.source).resolve()
    save_best = getattr(args, "save_best_validation", False)
    resume_prefix = getattr(args, "resume_prefix", None)
    checkpoint_path = output_file(args.output_prefix, "_checkpoint.pt")
    prefixes = [p for p in (args.output_prefix, args.backup_prefix) if p]
    suffixes = ("_checkpoint.pt", BEST_SUFFIX) if save_best else ("_checkpoint.pt",)
    destinations = [output_file(p, suffix).resolve() for p in prefixes for suffix in suffixes]
    if source in destinations or len(set(destinations)) != len(destinations):
        raise ValueError("Use distinct prefixes to preserve the source, local and backup checkpoints")
    if resume_prefix:
        if output_file(resume_prefix, "_checkpoint.pt").resolve() in destinations:
            raise ValueError("Choose a fresh output prefix to preserve the interrupted run")
        if getattr(args, "attention_dropout", 0.0):
            raise ValueError("Stage recovery requires deterministic training because RNG state was not saved")
    torch.set_num_threads(args.threads)
    source_checkpoint = torch.load(source, map_location="cpu", weights_only=True)
    validate_checkpoint(source_checkpoint)
    if source_checkpoint["digits"] != list(range(10)) or len(source_checkpoint["memories"]) != 10:
        raise ValueError("Requires all ten expert memories")
    config = dict(source_checkpoint["config"])
    width = getattr(args, "feature_size", None)
    if width is not None:
        if not 1 <= width <= source_checkpoint["parameter_count"]:
            raise ValueError("Feature size must be between 1 and the full parameter count")
        config["feature_size"] = width
    if getattr(args, "data_dir", None) is not None:
        config["data_dir"] = args.data_dir
    beta = getattr(args, "beta", None)
    if beta is None:
        beta = config.get("beta", 20.0)
    if not math.isfinite(beta) or beta <= 0:
        raise ValueError("beta must be finite and positive")
    config["beta"] = beta
    attention_dropout = getattr(args, "attention_dropout", 0.0)
    config["attention_dropout"] = attention_dropout
    seed = config["seed"]
    seed_variants = getattr(args, "seed_variants", 1)
    multi_seed = seed_variants > 1
    coefficient = training_coefficient(seed_variants, getattr(args, "mse_coefficient", None), resume_prefix)
    protect_checkpoints(prefixes, coefficient)
    config["mse_coefficient"] = coefficient
    print(f"Hopfield loss = association CE + {coefficient:g} × normalized parameter MSE", flush=True)
    reference_base_path, reference_seed_path = (getattr(args, name, None) for name in (
        "reference_cue_cache", "reference_seed_cache"))
    if bool(reference_base_path) != bool(reference_seed_path):
        raise ValueError("Provide both reference caches")
    reference_cache, reference_banks = None, None
    if reference_base_path:
        protected_paths = {source, Path(reference_base_path).resolve(), Path(reference_seed_path).resolve()}
        for prefix in prefixes:
            for suffix in (*suffixes, "_cue_cache.pt", "_seed_cache.pt", "_training.json"):
                if output_file(prefix, suffix).resolve() in protected_paths:
                    raise ValueError("Choose a new output prefix to preserve the source checkpoint and reference caches")
        reference_cache = torch.load(reference_base_path, map_location="cpu", weights_only=True)
        reference_seeds = torch.load(reference_seed_path, map_location="cpu", weights_only=True)
        if not multi_seed or seed_variants != reference_seeds["recipe"]["training_variants"]:
            raise ValueError("Use the same number of seed variants as in the reference cache")
        if reference_cache["recipe"]["augmentation"] != augmentation_config():
            raise ValueError("The reference cache uses a different cue augmentation recipe")
        if source_checkpoint["hopfield"]["feature_indices"].tolist() != reference_cache["recipe"]["feature_indices"]:
            raise ValueError("Reference cache coordinates differ from the source checkpoint")
        reference_banks, _ = load_banks(source_checkpoint, reference_cache, reference_seeds)
        del reference_seeds
    elif config["feature_size"] != source_checkpoint["config"]["feature_size"]:
        raise ValueError("Changing the feature width requires the original cue and seed caches as references")
    projection_mode = getattr(args, "projection_mode", None) or (
        checkpoint_projection_mode(source_checkpoint) if multi_seed else "shared")
    source_value = checkpoint_value_config(source_checkpoint)
    value_mode = getattr(args, "value_projection", None) or (
        source_value["value_projection"] if multi_seed else "identity")
    value_size = getattr(args, "value_block_size", None) or source_value["value_block_size"]
    value_seed = source_value["value_seed"]
    steps = args.hopfield_steps or config["hopfield_steps"]
    lr = args.hopfield_lr or config["hopfield_lr"]
    drop_after, final_lr = getattr(args, "lr_drop_after", None), getattr(args, "hopfield_lr_final", None)
    if multi_seed and drop_after is None and final_lr is None:
        drop_after, final_lr = config.get("lr_drop_after"), config.get("hopfield_lr_final")
    schedule = learning_rate_schedule(steps, lr, drop_after, final_lr)
    boundaries = {phase["start_step"] for phase in schedule[1:]} | {phase["end_step"] for phase in schedule[:-1]}
    print("Learning-rate schedule per trained stage: " + json.dumps(schedule), flush=True)
    torch.manual_seed(seed)
    VAE()  # Preserve the original projection initialization sequence.
    hopfield = make_retriever(source_checkpoint["parameter_count"], config["feature_size"],
                              config["association_size"], beta=beta, projection_mode=projection_mode,
                              value_projection=value_mode, value_block_size=value_size, value_seed=value_seed,
                              attention_dropout=attention_dropout)
    if config["feature_size"] == source_checkpoint["config"]["feature_size"]:
        saved_indices = source_checkpoint["hopfield"]["feature_indices"]
        if saved_indices.shape != hopfield.feature_indices.shape:
            raise ValueError("Source feature indices do not match the configured feature width")
        hopfield.feature_indices.copy_(saved_indices)
    hopfield.to(args.device)
    print(f"Projection mode: {projection_mode}; trainable weights: "
          f"{sum(p.numel() for p in hopfield.parameters())}", flush=True)
    if value_mode == "block_diagonal":
        print(f"Reversible Wv: blocks of {value_size}, bounded unit-lower-triangular. "
              "Exact inverse cancels Wv in the full-parameter objective; its analytical gradient is zero.", flush=True)
    fresh_state = copy.deepcopy(hopfield.state_dict())
    feature_indices = hopfield.feature_indices.cpu()
    initial = initial_vector(source_checkpoint["initial_vae"]).to(args.device)
    memories = source_checkpoint["memories"].detach().to(args.device)
    dataset = load_mnist(config["data_dir"], train=True)
    if reference_cache is None:
        splits = [digit_split(dataset, digit, seed + digit, config.get("train_limit", 0)) for digit in range(10)]
        counts = []
        for digit, (train, validation) in enumerate(splits):
            train_count = args.images_per_digit or len(train)
            if train_count < 1 or train_count > len(train) or args.validation_per_digit > len(validation):
                raise ValueError(f"Digit {digit}: requested {train_count} training/{args.validation_per_digit} "
                                 f"validation images; available {len(train)}/{len(validation)}")
            counts.append(train_count)
        recipe = {"seed": seed, "train_limit": config.get("train_limit", 0), "lr": config["lr"],
                  "counts": counts, "validation_per_digit": args.validation_per_digit,
                  "augmentation": augmentation_config(), "feature_indices": feature_indices.tolist()}
    else:
        # Refit each cue from the exact image and seed used in the reference experiment.
        recipe = {**reference_cache["recipe"], "feature_indices": feature_indices.tolist()}
        counts = recipe["counts"]
    cue_lr = recipe["lr"]
    # Fingerprint the expert bank and all cue-generation choices before reusing a cache.
    digest = hashlib.sha256()
    for value in (initial.cpu(), memories.cpu()):
        digest.update(value.numpy().tobytes())
    digest.update(json.dumps(recipe, sort_keys=True).encode())
    signature = digest.hexdigest()
    cache_path = output_file(args.output_prefix, "_cue_cache.pt")
    cache_source = Path(args.cue_cache) if getattr(args, "cue_cache", None) else cache_path
    if getattr(args, "cue_cache", None) and not cache_source.is_file():
        raise FileNotFoundError(f"Cue cache not found: {cache_source}. Restore the saved cache to local storage first.")
    cache = {"signature": signature, "recipe": recipe, "digits": []}
    if cache_source.exists():
        cache = torch.load(cache_source, map_location="cpu", weights_only=True)
        if cache["signature"] != signature:
            raise ValueError("Existing cue cache has different settings; choose another file prefix")
        print(f"Reusing cached cues for {len(cache['digits'])} digits", flush=True)
        if cache_source.resolve() != cache_path.resolve():
            save_torch(cache, cache_path)
    for digit in range(len(cache["digits"]), 10):
        if reference_cache is None:
            train, validation = splits[digit]
            print(f"Digit {digit}: {counts[digit]} training and {args.validation_per_digit} validation source images", flush=True)
            digit_cache = {
                "digit": digit,
                "train": cache_features(source_checkpoint["initial_vae"], dataset, train, counts[digit],
                                        feature_indices, cue_lr, args.device, seed + 1000 + digit * 10000),
                "validation": cache_features(source_checkpoint["initial_vae"], dataset, validation, args.validation_per_digit,
                                             feature_indices, cue_lr, args.device, seed + 1000000 + digit * 10000)}
        else:
            digit_cache = {"digit": digit}
            for split in ("train", "validation"):
                row = reference_cache["digits"][digit][split]
                print(f"Digit {digit}, {split}: regenerating {len(row['sources'])} paired cues", flush=True)
                features = features_for_sources(source_checkpoint["initial_vae"], dataset, row["sources"], row["seeds"],
                                                feature_indices, cue_lr, args.device)
                digit_cache[split] = {"sources": row["sources"], "seeds": row["seeds"], "features": features}
        cache["digits"].append(digit_cache)
        save_torch(cache, cache_path)
        backup(args, "_cue_cache.pt")
    # Also back up a reused cache when the backup destination is newly supplied.
    backup(args, "_cue_cache.pt")

    expanded = None
    if multi_seed:
        variant_path = output_file(args.output_prefix, "_seed_cache.pt")
        variant_source = Path(args.seed_cache) if getattr(args, "seed_cache", None) else variant_path
        if getattr(args, "seed_cache", None) and not variant_source.is_file():
            raise FileNotFoundError(f"Seed cache not found: {variant_source}")
        existing = torch.load(variant_source, map_location="cpu", weights_only=True) if variant_source.is_file() else None

        def persist_variants(value):
            save_torch(value, variant_path)
            backup(args, "_seed_cache.pt")

        expanded = prepare_seed_variants(cache, existing, source_checkpoint["initial_vae"], dataset,
                                         feature_indices, cue_lr, args.device, seed_variants, persist_variants)
        persist_variants(expanded)
        del existing
    banks = assemble_cue_banks(cache, expanded)
    source_banks = banks if reference_banks is None else reference_banks
    if reference_banks is not None:
        for split in banks:
            if any(not torch.equal(banks[split][field], reference_banks[split][field])
                   for field in ("sources", "seeds", "targets")):
                raise ValueError(f"Regenerated {split} cues do not match reference images, seeds and labels")
    source_retriever = retriever_from_checkpoint(source_checkpoint, args.device).eval()

    def frozen_metrics(bank):
        return CompactObjective(source_retriever, bank["features"].to(args.device),
                                bank["targets"].to(args.device), memories, initial,
                                coefficient=coefficient).metrics()

    frozen = {split: frozen_metrics(bank) for split, bank in source_banks.items()}
    if multi_seed:
        original = assemble_cue_banks(reference_cache if reference_cache is not None else cache)["train"]
        frozen["cached_training"] = frozen_metrics(original)
        del original
    del source_retriever, source_banks, cache, expanded
    train_features = banks["train"]["features"].to(args.device)
    val_features = banks["validation"]["features"].to(args.device)
    targets = banks["train"]["targets"].to(args.device)
    val_targets = banks["validation"]["targets"].to(args.device)
    if multi_seed:
        heldout_features = banks["heldout_seed"]["features"].to(args.device)
        heldout_targets = banks["heldout_seed"]["targets"].to(args.device)
    comparing_widths = reference_banks is not None
    del reference_banks, reference_cache
    report = {"source_checkpoint": str(source), "config": dict(vars(args), mse_coefficient=coefficient),
              "training_config": config, "mse_coefficient": coefficient,
              "lr_schedule": schedule,
              "projection_mode": projection_mode,
              "value_projection": value_mode, "value_block_size": value_size, "value_seed": value_seed,
              "attention_dropout": attention_dropout,
              "trainable_parameters": sum(p.numel() for p in hopfield.parameters()),
              "augmentation_profile": PROFILE, "augmentation_config": augmentation_config(),
              "plot_title": f"Balanced 80-view cues, per-update shuffle ({projection_mode} projections, beta={beta:g})",
              "frozen_original": frozen,
              "frozen_original_description": (
                  "Source projection scored on the original paired caches" if comparing_widths else
                  f"Source projection ({checkpoint_projection_mode(source_checkpoint)}) on the new cues"),
              "train_cues": len(targets), "validation_cues": len(val_targets),
              "training_images": sum(counts), "seed_variants": seed_variants,
              "heldout_seed_cues": len(heldout_targets) if multi_seed else 0,
              "seed_stride": SEED_STRIDE if multi_seed else None,
              "protocol": "Five independent 16-view draws from fresh permutations of one image's 80-view pool. "
                          "Views may recur across updates. Distinct source images from the original 90/10 split. "
                          "Validation images previously selected the experts and supply no gradients. "
                          f"Full-batch CE + {coefficient:g} × normalized full-parameter MSE. No test data.", "stages": []}
    if save_best:
        report["protocol"] += (" Select the highest validation cue accuracy after an update in the "
                               "ten-digit stage only. Keep the earliest tie and save final weights separately.")
    if attention_dropout:
        report["plot_title"] += f", attention dropout p={attention_dropout:g}"
        report["protocol"] += (" During training, post-softmax inverted dropout masks only the absolute"
                               " expert readout for parameter MSE. Association CE and all reported metrics"
                               " use the clean softmax.")
    if multi_seed:
        report["protocol"] += (f" Average equally over {seed_variants} training seed realizations per image. "
                               "Reuse original cues as variant one. Hold out the next seed-offset role "
                               "on the identical training images; no gradients or checkpoint selection from that role. "
                               "Validation source images and cues are unchanged from the base cache.")
        report["plot_title"] += f", {seed_variants} training seeds/image"
    if value_mode == "block_diagonal":
        report["plot_title"] += ", reversible block Wv"
        report["protocol"] += (" Values are Wv times full expert parameters; triangular solves reverse Wv. "
                               "Blocks stay invertible by construction. Exact reversal preserves the memory mixture "
                               "and yields zero analytical Wv gradient under this objective. No auxiliary loss added.")
        report["initial_value_roundtrip"] = hopfield.value_projection.diagnostics(memories)

    def inference_checkpoint(digits_seen):
        # Both files use the evaluator's normal schema. Only the final file needs the large replay bank.
        return {"experiment": "single_image_5update_v1", "cue_representation": "parameter_delta_v1",
                "hopfield_cue_protocol": PROFILE, "augmentation_profile": PROFILE,
                "augmentation_config": augmentation_config(), "cue_sampling": SAMPLING,
                "projection_mode": projection_mode,
                "value_projection": value_mode, "value_block_size": value_size, "value_seed": value_seed,
                "config": {**config, "hopfield_steps": steps, "hopfield_lr": lr,
                           "projection_mode": projection_mode,
                           "value_projection": value_mode, "value_block_size": value_size, "value_seed": value_seed,
                           "hopfield_lr_final": final_lr, "lr_drop_after": drop_after, "seed_variants": seed_variants},
                "seed_variants": seed_variants, "mse_coefficient": coefficient,
                "heldout_seed_offset": seed_variants * SEED_STRIDE if multi_seed else None,
                "lr_schedule": schedule, "parameter_count": source_checkpoint["parameter_count"],
                "initial_vae": source_checkpoint["initial_vae"], "memories": source_checkpoint["memories"],
                "digits": list(range(digits_seen)), "source_checkpoint": str(source),
                "hopfield": {k: v.to("cpu", copy=True) for k, v in hopfield.state_dict().items()}}

    hopfield.load_state_dict(fresh_state)
    completed, global_step = 0, 0
    if resume_prefix:
        completed = restore_completed_stage(resume_prefix, inference_checkpoint(10), banks["train"], hopfield, report)
        global_step = report["resumed_from"]["global_step"]
        print(f"Restored stage {completed}. Starting stage {completed + 1} at global update {global_step + 1}",
              flush=True)
    for digit in range(completed, 10):
        select_best = save_best and digit + 1 == len(memories)

        def stage_objective(features, labels, mask):
            return CompactObjective(hopfield, features[mask], labels[mask], memories[:digit + 1],
                                    initial, coefficient=coefficient)

        train_mask, val_mask = targets <= digit, val_targets <= digit
        train_objective = stage_objective(train_features, targets, train_mask)
        val_objective = stage_objective(val_features, val_targets, val_mask)
        if multi_seed:
            heldout_mask = heldout_targets <= digit
            heldout_objective = stage_objective(heldout_features, heldout_targets, heldout_mask)
        history = []

        def record(step):
            rate = schedule[0]["lr"] if step == 0 else next(
                phase["lr"] for phase in schedule if phase["start_step"] <= step <= phase["end_step"])
            history.append({"step": step, "lr": rate, "train": train_objective.metrics(), "validation": val_objective.metrics()})
            if multi_seed:
                history[-1]["heldout_seed"] = heldout_objective.metrics()
            if hopfield.value_projection is not None:
                history[-1]["value_roundtrip"] = hopfield.value_projection.diagnostics(memories[:digit + 1])
                parameter = hopfield.value_projection.raw_lower
                history[-1]["value_gradient_norm"] = None if parameter.grad is None else float(parameter.grad.norm())
                history[-1]["value_parameter_change_norm"] = float((parameter.detach() - fresh_state["value_projection.raw_lower"]).norm())

        record(0)
        if digit:
            optimizer = torch.optim.Adam(hopfield.parameters(), lr=lr)
            for step in range(1, steps + 1):
                previous_rate = optimizer.param_groups[0]["lr"]
                active_rate = set_learning_rate(optimizer, step, schedule)
                if active_rate != previous_rate:
                    print(f"Stage {digit + 1}, update {step}: learning rate -> {active_rate:g}", flush=True)
                optimizer.zero_grad()
                train_objective()[0].backward()
                optimizer.step()
                global_step += 1
                if select_best or step % args.log_every == 0 or step == steps or step in boundaries:
                    record(step)
                if select_best:
                    accuracy = history[-1]["validation"]["cue_accuracy"]
                    best = report.get("best_validation")
                    if best is None or accuracy > best["validation"]["cue_accuracy"]:
                        best = {"digits_seen": digit + 1, "global_step": global_step, **history[-1]}
                        report["best_validation"] = best
                        snapshot = inference_checkpoint(digit + 1)
                        snapshot["best_validation"] = best
                        save_torch(snapshot, output_file(args.output_prefix, BEST_SUFFIX))
                        backup(args, BEST_SUFFIX)
                        print(f"Best validation {accuracy:.2%} at step {step} (global {global_step})", flush=True)
        else:
            record(steps)
        report["stages"].append({"digits_seen": digit + 1, "train_cues": int(train_mask.sum()),
                                  "validation_cues": int(val_mask.sum()), "steps": steps, "lr": lr,
                                  "lr_schedule": schedule, "history": history,
                                  "training_images": sum(counts[:digit + 1]),
                                  "heldout_seed_cues": int(heldout_mask.sum()) if multi_seed else 0})
        if comparing_widths and digit + 1 == len(memories):
            report["feature_width_comparison"] = [
                {"split": split, "old_feature_size": source_checkpoint["config"]["feature_size"],
                 "new_feature_size": len(feature_indices),
                 "old_accuracy_pct": 100 * frozen[split]["cue_accuracy"],
                 "new_accuracy_pct": 100 * history[-1][split]["cue_accuracy"],
                 "accuracy_change_pp": 100 * (history[-1][split]["cue_accuracy"] - frozen[split]["cue_accuracy"])}
                for split in banks]
        output_file(args.output_prefix, "_training.json").write_text(json.dumps(report, indent=2) + "\n")
        trained = inference_checkpoint(digit + 1)
        trained.update({"cue_features": train_features[train_mask].detach().cpu(),
                        "targets": targets[train_mask].cpu(),
                        "cue_source_indices": banks["train"]["sources"][train_mask.cpu()],
                        "cue_seeds": banks["train"]["seeds"][train_mask.cpu()]})
        save_torch(trained, checkpoint_path)
        backup(args, "_checkpoint.pt")
        backup(args, "_training.json")
        print(f"Stage {digit + 1}: " + json.dumps(history[-1]), flush=True)
    if comparing_widths:
        print("Paired coordinate-width comparison: " + json.dumps(report["feature_width_comparison"], indent=2),
              flush=True)
    return report


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, help="Existing ten-expert checkpoint, baseline or augmented")
    parser.add_argument("--output-prefix", default="balanced80", help="File prefix in an existing directory")
    parser.add_argument("--backup-prefix", help="Optional file prefix in an existing Drive directory")
    parser.add_argument("--resume-prefix", help="Resume after a completed stage 1–9 using its local "
                        "_checkpoint.pt and _training.json. Use a fresh output prefix.")
    parser.add_argument("--save-best-validation", action="store_true",
                        help="Score each update of the ten-digit stage and save the earliest model with "
                             "maximum validation cue accuracy to <prefix>_best_validation_checkpoint.pt")
    parser.add_argument("--cue-cache", help="Reuse an existing cue cache under a new output prefix")
    parser.add_argument("--feature-size", type=int, help="Width of the new cue/key coordinate grid")
    parser.add_argument("--reference-cue-cache", help="Original cue cache for a paired width comparison")
    parser.add_argument("--reference-seed-cache", help="Original expanded seed cache for a paired width comparison")
    parser.add_argument("--data-dir", help="Override the source checkpoint's MNIST cache directory")
    parser.add_argument("--beta", type=float, help="Inverse temperature for training and retrieval (legacy default: 20)")
    parser.add_argument("--attention-dropout", type=float, default=0.0,
                        help="Post-softmax dropout for the parameter readout during training")
    parser.add_argument("--projection-mode", choices=("shared", "separate"),
                        help="Default shared; multi-seed training inherits the source mode unless overridden")
    parser.add_argument("--value-projection", choices=("identity", "block_diagonal"),
                        help="Optional invertible block Wv with exact reversal; multi-seed default inherits source")
    parser.add_argument("--value-block-size", type=int, help="Default 16; blocks are unit-lower-triangular and bounded")
    parser.add_argument("--mse-coefficient", type=float,
                        help="Weight of normalized parameter MSE. Defaults to 0.01 for two cue seeds, "
                             "1 otherwise. Resuming preserves the saved coefficient.")
    parser.add_argument("--seed-variants", type=int, default=1,
                        help="Training seed realizations per image; >1 also adds one held-out seed role")
    parser.add_argument("--seed-cache", help="Reuse or resume an existing expanded seed cache under a new prefix")
    parser.add_argument("--images-per-digit", type=int, default=500, help="Distinct training sources per digit; 0 uses all")
    parser.add_argument("--validation-per-digit", type=int, default=100)
    parser.add_argument("--hopfield-steps", type=int, help="Default: original optimizer steps per replay stage")
    parser.add_argument("--hopfield-lr", type=float, help="Default: original Hopfield learning rate")
    parser.add_argument("--lr-drop-after", type=int, help="Switch learning rate after this optimizer update in each stage")
    parser.add_argument("--hopfield-lr-final", type=float, help="Learning rate for updates after lr-drop-after")
    parser.add_argument("--log-every", type=int, default=5)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if (args.images_per_digit < 0 or min(args.validation_per_digit, args.log_every, args.threads, args.seed_variants) < 1
            or (args.hopfield_steps is not None and args.hopfield_steps < 1)
            or (args.hopfield_lr is not None and args.hopfield_lr <= 0)):
        parser.error("Counts and learning rates must be positive; images-per-digit may be zero")
    if (args.lr_drop_after is None) != (args.hopfield_lr_final is None):
        parser.error("Provide both --lr-drop-after and --hopfield-lr-final")
    if args.lr_drop_after is not None and (args.lr_drop_after < 1 or args.hopfield_lr_final <= 0):
        parser.error("LR drop step and final learning rate must be positive")
    if args.seed_cache and args.seed_variants < 2:
        parser.error("--seed-cache requires --seed-variants greater than one")
    if args.value_block_size is not None and args.value_block_size < 1:
        parser.error("Value block size must be positive")
    if not 0 <= args.attention_dropout < 1:
        parser.error("Attention dropout must be in [0, 1)")
    return args


if __name__ == "__main__":
    run(parse_args())
