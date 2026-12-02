"""Compare learned-value effective-energy retrieval with the saved cosine baseline."""

import argparse
import hashlib
import json
from pathlib import Path

import torch

from tests.vae_parameter_memory.hopfield import retriever_from_checkpoint
from tests.vae_parameter_memory.vae import VAE, initial_vector
from tests.vae_single_image_memory.seed_variants import assemble_cue_banks
from tests.vae_single_image_memory.train_balanced import CompactObjective

from .training import metrics, normalized_gram
from .value_dropout import ProjectedValueHopfield, projected_parameter_mse, train_projected_stage


def compare(previous, old_model, features, targets, experts, initial, *, dropout_p):
    """Replay the saved schedule, then compare accuracy on the same validation cues."""
    if old_model.beta != 15 or not old_model.separate_projections or old_model.value_projection is not None:
        raise ValueError("Expected the beta=15 separate-projection cosine baseline with identity values")
    old_model.eval().requires_grad_(False)
    config = previous["config"]
    torch.manual_seed(config["seed"])
    VAE()  # Match the original query/key initialization sequence.
    model = ProjectedValueHopfield(
        features["train"].shape[1], experts.shape[1], config["association_size"], dropout_p=dropout_p
    ).to(experts)

    for count in range(1, len(experts) + 1):
        active = targets["train"] < count
        stage = train_projected_stage(model, features["train"][active], targets["train"][active],
                                      experts[:count], previous["lr_schedule"])
        print(f"Replay {count}/{len(experts)}: train top-1 {stage['correct'] / stage['cues']:.2%}", flush=True)

    model.eval()
    with torch.inference_mode():
        x, y = features["validation"], targets["validation"]
        old_weights = CompactObjective(old_model, x, y, experts, initial).associations()
        old_metrics = metrics(old_weights, y, normalized_gram(experts, initial))
        new_weights = model.associations(x, experts, steps=1)
        values = model.project_values(experts)
        scale = experts.shape[1] * experts.var(unbiased=False).clamp_min(1e-8).double()
        new_mse = projected_parameter_mse(new_weights, values, y, experts, scale)
        new_correct = int(new_weights.argmax(-1).eq(y).sum())
    return model, {
        "validation_cues": len(y),
        "cosine_accuracy_pct": 100 * old_metrics["correct"] / len(y),
        "effective_energy_accuracy_pct": 100 * new_correct / len(y),
        "accuracy_change_pp": 100 * (new_correct - old_metrics["correct"]) / len(y),
        "cosine_normalized_parameter_mse": old_metrics["soft_mse"],
        "effective_energy_normalized_parameter_mse": new_mse.item(),
        "training_dropout_p": dropout_p,
        "refinement_steps": 1,
    }


def load_banks(previous, base, seeds):
    """Validate that the cue caches match the frozen cosine run's training inputs."""
    digits = previous["digits"]
    if digits != list(range(len(previous["memories"]))) or any(
        [row["digit"] for row in cache["digits"]] != digits for cache in (base, seeds)
    ):
        raise ValueError("Cue cache and checkpoint digit orders differ")
    initial = initial_vector(previous["initial_vae"])
    fingerprint = hashlib.sha256()
    for tensor in (initial, previous["memories"]):
        fingerprint.update(tensor.contiguous().numpy().tobytes())
    fingerprint.update(json.dumps(base["recipe"], sort_keys=True).encode())
    if fingerprint.hexdigest() != base["signature"] or seeds["recipe"]["base_signature"] != base["signature"]:
        raise ValueError("Cue cache, seed cache, and expert bank signatures differ")
    banks = assemble_cue_banks(base, seeds)
    for field, saved in (("features", "cue_features"), ("targets", "targets"),
                         ("sources", "cue_source_indices"), ("seeds", "cue_seeds")):
        if not torch.equal(banks["train"][field], previous[saved]):
            raise ValueError(f"Cached training {field} differs from the baseline checkpoint")
    if torch.isin(banks["train"]["sources"], banks["validation"]["sources"]).any():
        raise ValueError("Training and validation source images overlap")
    return banks, initial


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="Completed cosine beta=15 checkpoint")
    parser.add_argument("--cue-cache", type=Path, required=True)
    parser.add_argument("--seed-cache", type=Path, required=True)
    parser.add_argument("--dropout-p", type=float, default=0.2, help="Training dropout on final associations")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if not 0 <= args.dropout_p < 1:
        parser.error("--dropout-p must be in [0, 1)")

    previous, base, seeds = (
        torch.load(path, map_location="cpu", weights_only=True)
        for path in (args.source, args.cue_cache, args.seed_cache)
    )
    banks, initial = load_banks(previous, base, seeds)
    old_model = retriever_from_checkpoint(previous, args.device)
    if old_model.feature_indices.cpu().tolist() != base["recipe"]["feature_indices"]:
        raise ValueError("Cached features and cosine checkpoint use different coordinates")
    features = {name: bank["features"].to(args.device) for name, bank in banks.items()}
    targets = {name: bank["targets"].to(args.device) for name, bank in banks.items()}
    _, report = compare(previous, old_model, features, targets, previous["memories"].to(args.device),
                        initial.to(args.device), dropout_p=args.dropout_p)
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
