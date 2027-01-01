"""Paired two-seed experiments on the coefficient of normalized parameter MSE.

Use compare_loss_coefficients.ipynb for Drive input, checkpoint export and plots.
The original balanced trainer and ModernHopfield layer stay unchanged.
"""
import hashlib
import json
import math
from pathlib import Path

import torch
from torch.nn import functional as F

from .balanced_cues import PROFILE
from .evaluate import validate_checkpoint
from .seed_variants import assemble_cue_banks, SEED_STRIDE
from .train_balanced import (BEST_SUFFIX, CompactObjective, learning_rate_schedule,
                             set_learning_rate)
from tests.vae_parameter_memory.hopfield import make_retriever, retriever_from_checkpoint
from tests.vae_parameter_memory.vae import VAE, initial_vector


REFERENCE_TRAINER = "6ef4261373e6f719b83fa2dc897e87ba61ad4275"
CACHE_PREFIX = "balanced80_qk_seeds3_beta15_f16384"


class LossObjective(CompactObjective):
    """Keep the two raw diagnostics. Only change the scalar used for backpropagation."""

    def __init__(self, *args, coefficient, **kwargs):
        if not math.isfinite(coefficient) or coefficient < 0:
            raise ValueError("The MSE coefficient must be finite and nonnegative")
        super().__init__(*args, **kwargs)
        self.coefficient = coefficient

    def __call__(self, *, apply_dropout=True):
        _, ce, nmse, accuracy = super().__call__(apply_dropout=apply_dropout)
        # At zero the optimized scalar has no path through the MSE computation.
        loss = ce if self.coefficient == 0 else ce + self.coefficient * nmse
        return loss, ce, nmse, accuracy


def fresh_model(checkpoint):
    """Replay the reference RNG sequence. Reuse coordinates only, never fitted Wq/Wk."""
    config = checkpoint["config"]
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(config["projection_seed"])
        VAE()
        model = make_retriever(checkpoint["parameter_count"], config["feature_size"],
                               config["association_size"], beta=config["beta"],
                               projection_mode="separate", value_projection="identity")
    model.feature_indices.copy_(checkpoint["hopfield"]["feature_indices"])
    return model


def projection_hash(model):
    digest = hashlib.sha256()
    for name, param in model.named_parameters():
        digest.update(name.encode())
        digest.update(param.detach().cpu().contiguous().numpy())
    return digest.hexdigest()


def bank_hash(bank):
    digest = hashlib.sha256()
    for key in ("features", "targets", "sources", "seeds"):
        digest.update(bank[key].contiguous().numpy())
    return digest.hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verified_banks(checkpoint, base, expanded, audit):
    """Recreate the paired study's ordered train, validation and fourth-seed banks."""
    context = audit["context"]
    fingerprint = hashlib.sha256()
    for vec in (initial_vector(checkpoint["initial_vae"]), checkpoint["memories"]):
        fingerprint.update(vec.contiguous().numpy())
    fingerprint.update(json.dumps(base["recipe"], sort_keys=True).encode())
    require(fingerprint.hexdigest() == context["expert_recipe"] == base["signature"]
            == expanded["recipe"]["base_signature"], "Expert parameters or cache recipe differ")
    require(checkpoint["hopfield"]["feature_indices"].tolist() == base["recipe"]["feature_indices"],
            "Cache and projection coordinates differ")
    require(expanded["recipe"]["training_variants"] == 3 and audit["common_heldout_variant"] == 4,
            "Expected the paired study's shared three-realization cache with held-out realization 4")
    for cache in (base, expanded):
        require([r["digit"] for r in cache["digits"]] == checkpoint["digits"], "Mismatched digit order")
    for row, extra in zip(base["digits"], expanded["digits"]):
        train = row["train"]
        require(torch.equal(extra["sources"], train["sources"])
                and torch.equal(extra["original_seeds"], train["seeds"]), "Mismatched sources")
        for offset, role in ((1, "train_seed_2"), (3, "heldout_seed")):
            require(torch.equal(extra["roles"][role]["seeds"], train["seeds"] + offset * SEED_STRIDE),
                    f"Unexpected episode seeds for {role}")

    # Preserve the shared fourth realization for evaluation. Realization 3 was
    # a diagnostic inside the original trainer and never contributes a gradient.
    paired = dict(expanded, recipe=dict(expanded["recipe"], training_variants=2))
    banks = assemble_cue_banks(base, paired)
    for split, key in (("train", "training"), ("validation", "validation"), ("heldout_seed", "heldout")):
        require(bank_hash(banks[split]) == context[key], f"{split} cues differ from the two-seed report")
    require(not torch.isin(banks["validation"]["sources"], banks["train"]["sources"]).any(),
            "Validation images overlap training")
    return banks


def load_pt(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def load_reference(folder, study_id=""):
    """Select the two-seed run at update 5061 and verify its frozen inputs."""
    folder = Path(folder)
    require(not study_id or study_id.isalnum(), "Use the original alphanumeric study ID")
    pattern = f"balanced80_2vs3_{study_id or '*'}_init42_seeds2_training.json"
    for path in sorted(folder.glob(pattern), reverse=True):
        report = json.loads(path.read_text())
        if (report["projection_seed"] == 42 and report["seed_variants"] == 2
                and report["best_validation"]["global_step"] == 5061):
            break
    else:
        raise FileNotFoundError(f"No two-seed reference at step 5061 matching {pattern} in {folder}")
    audit = report["audit"]
    prefix = audit["saved_prefix"]
    require(Path(prefix).name == prefix and prefix.startswith(path.name.removesuffix("_training.json") + "_"),
            "Unexpected saved checkpoint prefix")
    ck = load_pt(folder / (prefix + BEST_SUFFIX))
    validate_checkpoint(ck)
    cfg = ck["config"]
    require(ck["digits"] == list(range(10)) and ck["augmentation_profile"] == PROFILE
            and ck["projection_mode"] == "separate" and ck["value_projection"] == "identity"
            and ck["seed_variants"] == cfg["seed_variants"] == 2 and cfg["projection_seed"] == 42
            and cfg["feature_size"] == 16384 and cfg["association_size"] == 64 and cfg["beta"] == 15
            and cfg.get("attention_dropout", 0) == 0 and ck.get("mse_coefficient", 1) == 1,
            "Unexpected reference architecture or training configuration")
    require(audit["context"]["trainer"] == REFERENCE_TRAINER
            and report["lr_schedule"] == ck["lr_schedule"] == learning_rate_schedule(600, .0005, 300, .0003)
            and projection_hash(fresh_model(ck)) == report["initial_projection_sha256"],
            "Trainer, schedule or seeded initial projections differ from the original study")
    history = report["stages"][-1]["history"]
    require([r["step"] for r in history] == list(range(601)), "Incomplete ten-digit history")
    winner = max(history[1:], key=lambda r: r["validation"]["cue_accuracy"])
    require(ck["best_validation"] == report["best_validation"] ==
            dict(winner, global_step=4800 + winner["step"], digits_seen=10)
            and abs(winner["validation"]["cue_accuracy"] - .871) < 1e-6,
            "Expected the original best checkpoint at 87.10% validation accuracy")
    banks = verified_banks(ck, load_pt(folder / (CACHE_PREFIX + "_cue_cache.pt")),
                           load_pt(folder / (CACHE_PREFIX + "_seed_cache.pt")), audit)
    require([len(banks[k]["targets"]) for k in ("train", "validation", "heldout_seed")]
            == [10000, 1000, 5000], "Unexpected cue counts")
    return ck, report, banks


def objective(model, checkpoint, bank, device, *, coefficient=1.0):
    return LossObjective(model, bank["features"].to(device), bank["targets"].to(device),
                         checkpoint["memories"].to(device), initial_vector(checkpoint["initial_vae"]).to(device),
                         coefficient=coefficient)


@torch.no_grad()
def check_score(checkpoint, bank, expected, device):
    model = retriever_from_checkpoint(checkpoint, device).eval()
    weights = objective(model, checkpoint, bank, device).associations()
    score = (weights.argmax(-1).cpu() == bank["targets"]).float().mean().item()
    require(abs(score - expected) < 1e-6, f"Checkpoint scored {score:.4%}, expected {expected:.4%}")
    return score


def check_gradients(reference, train, device):
    """Check the actual initialization and a small sample before long training runs."""
    model = fresh_model(reference).to(device)
    idx = torch.arange(0, len(train["targets"]), max(1, len(train["targets"]) // 40))
    args = (model, train["features"][idx].to(device), train["targets"][idx].to(device),
            reference["memories"].to(device), initial_vector(reference["initial_vae"]).to(device))
    original = CompactObjective(*args)
    for coefficient in (1., .01, 0.):
        total, ce, mse, _ = original()
        expected = {1.: total, .01: ce + .01 * mse, 0.: ce}[coefficient]
        actual = LossObjective(*args, coefficient=coefficient)()[0]
        torch.testing.assert_close(actual, expected)
        for g, ref in zip(torch.autograd.grad(actual, model.parameters()),
                          torch.autograd.grad(expected, model.parameters())):
            torch.testing.assert_close(g, ref)


def train_model(reference, report, banks, coefficient, device):
    """Fit independent projections, resetting Adam at each new digit as in train_balanced."""
    model = fresh_model(reference)
    signature = projection_hash(model)
    require(signature == report["initial_projection_sha256"], "Projection initialization differs")
    model.to(device).train()
    schedule = reference["lr_schedule"]
    steps = schedule[-1]["end_step"]
    memories = reference["memories"].detach().to(device)
    initial = initial_vector(reference["initial_vae"]).to(device)
    data = {key: (banks[key]["features"].to(device), banks[key]["targets"].to(device))
            for key in ("train", "validation")}
    stages, best, update = [], None, 0

    def snapshot():
        # The reference supplies the frozen VAE state and inference configuration only.
        result = {key: val for key, val in reference.items() if key not in ("hopfield", "best_validation")}
        result.update(mse_coefficient=coefficient, global_step=update,
                      config=dict(reference["config"], mse_coefficient=coefficient),
                      hopfield={key: val.detach().to("cpu", copy=True)
                                for key, val in model.state_dict().items()})
        return result

    for n in range(1, len(memories) + 1):
        objectives = {}
        for split, (features, targets) in data.items():
            mask = targets < n
            objectives[split] = LossObjective(model, features[mask], targets[mask], memories[:n],
                                               initial, coefficient=coefficient)
        history = []

        def record(step, rate):
            history.append(dict(step=step, lr=rate, **{k: obj.metrics() for k, obj in objectives.items()}))

        record(0, schedule[0]["lr"])
        if n == 1:
            record(steps, schedule[0]["lr"])
        else:
            adam = torch.optim.Adam(model.parameters(), lr=schedule[0]["lr"])
            log_steps = {r["step"] for r in report["stages"][n - 1]["history"]}
            for step in range(1, steps + 1):
                rate = set_learning_rate(adam, step, schedule)
                adam.zero_grad()
                objectives["train"]()[0].backward()
                adam.step()
                update += 1
                if n == len(memories) or step in log_steps or step == steps:
                    record(step, rate)
                if n == len(memories):
                    score = history[-1]["validation"]["cue_accuracy"]
                    if best is None or score > best["best_validation"]["validation"]["cue_accuracy"]:
                        best = snapshot()
                        best["best_validation"] = dict(history[-1], global_step=update, digits_seen=n)
        stages.append(dict(digits_seen=n, steps=steps, history=history))
        print(f"λ={coefficient:g} · {n} digits · update {update} · "
              f"validation {history[-1]['validation']['cue_accuracy']:.2%}", flush=True)
    final = snapshot()
    result = dict(mse_coefficient=coefficient, initial_projection_sha256=signature, seed_variants=2,
                  projection_seed=reference["config"]["projection_seed"], lr_schedule=schedule,
                  best_validation=best["best_validation"], stages=stages)
    return best, final, result


def verify_trial(reference, source_report, banks, coefficient, best, final, result, device):
    """Check saved weights and the earliest validation winner before reusing a run."""
    require(result["mse_coefficient"] == coefficient and result["lr_schedule"] == reference["lr_schedule"]
            and result["initial_projection_sha256"] == source_report["initial_projection_sha256"],
            "Run configuration mismatch")
    history = result["stages"][-1]["history"]
    steps = reference["lr_schedule"][-1]["end_step"]
    offset = (len(reference["digits"]) - 2) * steps
    require([r["step"] for r in history] == list(range(steps + 1)) and final["global_step"] == offset + steps,
            "Incomplete final stage")
    winner = max(history[1:], key=lambda r: r["validation"]["cue_accuracy"])
    require(result["best_validation"] == best["best_validation"] ==
            dict(winner, global_step=offset + winner["step"], digits_seen=len(reference["digits"])),
            "Best checkpoint differs from the first validation maximum")
    for ck, row in ((best, winner), (final, history[-1])):
        require(ck["mse_coefficient"] == coefficient and
                ck["config"] == dict(reference["config"], mse_coefficient=coefficient)
                and torch.equal(ck["memories"], reference["memories"])
                and torch.equal(initial_vector(ck["initial_vae"]), initial_vector(reference["initial_vae"]))
                and torch.equal(ck["hopfield"]["feature_indices"], reference["hopfield"]["feature_indices"]),
                "The experts, coordinates or model configuration changed")
        check_score(ck, banks["validation"], row["validation"]["cue_accuracy"], device)


@torch.no_grad()
def soft_scores(checkpoint, bank, dataset, device, batch_size=64):
    """Evaluate frozen soft retrieval in batches. Images only enter VAE reconstruction."""
    require(torch.equal(dataset.targets[bank["sources"]], bank["targets"]),
            "MNIST labels and cached source indices differ")
    model = retriever_from_checkpoint(checkpoint, device).eval()
    weights = objective(model, checkpoint, bank, device).associations()
    memories = checkpoint["memories"].to(device)
    initial = initial_vector(checkpoint["initial_vae"]).to(device)
    deltas = memories - initial
    variance = memories.var(unbiased=False).clamp_min(1e-8)
    vae = VAE().to(device).eval()
    sizes = [p.numel() for p in vae.parameters()]

    def decode(vector, image):
        params = {name: block.view_as(p)
                  for (name, p), block in zip(vae.named_parameters(), vector.split(sizes))}
        return torch.func.functional_call(vae, params, (image,), {"sample": False})[0].flatten()

    targets = bank["targets"].to(device)
    confidence, predicted = weights.max(-1)
    ce = F.nll_loss(weights.clamp_min(1e-12).log(), targets, reduction="none")
    nmse, bce = [], []
    for start in range(0, len(weights), batch_size):
        sl = slice(start, start + batch_size)
        # Same identity-value readout and shared origin as retrieve_parameters.
        retrieved = weights[sl] @ deltas + initial
        nmse.append((retrieved - memories[targets[sl]]).square().mean(-1) / variance)
        images = dataset.images[bank["sources"][sl]].to(device)
        logits = torch.vmap(decode)(retrieved, images)
        bce.append(F.binary_cross_entropy_with_logits(logits, images, reduction="none").sum(-1))
    return dict(source=bank["sources"], seed=bank["seeds"], digit=bank["targets"],
                predicted=predicted.cpu(), confidence=confidence.cpu(), correct=(targets == predicted).cpu(),
                ce=ce.cpu(), nmse=torch.cat(nmse).cpu(), bce=torch.cat(bce).cpu())
