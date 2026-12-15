# Experiment 2: five-update cues and single-image test adaptation

## Cosine reference run

Cell 10 of `MNIST-Class IL (1).ipynb` completed the **16,384-coordinate**
run on 2026-12-02 at
[`c31c3b4`](https://github.com/GuYijun01/hopfield-layers/commit/c31c3b4616596f56340c0b9f6332c576c7dc3b6e).
See the [Python file guide](../README.md#python-files-for-cosine-retrieval)
for the training, cue generation and retrieval code.

VAE2 starts from the shared initialization and takes five Adam updates on
[balanced views](#balanced-transforms-per-update-shuffle-and-more-source-images)
of one image. The cue and each expert key use parameter changes relative to
that same initialization. Both select **16,384 evenly spaced coordinates**
(10.91% of 150,139).

The retriever standardizes both inputs using the expert bank's per-coordinate
mean and standard deviation. It applies separate bias-free query and key
matrices, then normalizes each projected vector to unit length. The association
weights are `softmax(15 × cosine_similarity)`. Each matrix has shape
64 × 16,384, giving **2,097,152 trainable weights** in total.

With identity values, the retriever mixes full expert deltas and adds back
the shared initialization. This yields the weighted average of the frozen
experts' full 150,139-parameter vectors without a learned value projection.

### Recorded results

Both widths used beta=15 and the same source images and seeds.
Three seeds per training image produced 15,000 cues. A fourth seed tested
the same 5,000 images, while validation used 1,000 different images.
Each trained stage used 600 Adam updates at 0.0005 for steps 1–300 and
0.0003 for steps 301–600.

| Final stage, step 600 | 2,048 coordinates | 16,384 coordinates |
| --- | ---: | ---: |
| Training accuracy | 93.77% | 97.95% |
| Validation accuracy | 88.00% | 88.30% |
| Held-out-seed accuracy | 89.94% | 90.50% |

Cell 12 reports the best logged validation accuracy of **88.70% at step 535**.
The saved final checkpoint is from step 600. These results cover the training
and validation splits only. The notebook reports no official MNIST test score
for this run.

### Reproduce the width comparison

Run this cell from the repository root at `c31c3b4` with Drive mounted in Colab.
The original 2,048-coordinate caches identify the images and seeds used to
regenerate the wider cues. The `_repeat` suffix preserves the original run.

```bash
%%bash
folder=/content/drive/MyDrive/NEURO/hopfield_experiment2
python -m tests.vae_single_image_memory.train_balanced \
  --source "$folder/balanced80_qk_seeds3_beta15_20261128T015215633918Z_checkpoint.pt" \
  --reference-cue-cache "$folder/balanced80_qk_seeds3_cue_cache.pt" \
  --reference-seed-cache "$folder/balanced80_qk_seeds3_seed_cache.pt" \
  --feature-size 16384 --seed-variants 3 --beta 15 \
  --projection-mode separate --value-projection identity \
  --data-dir /content/mnist-data --device cuda \
  --output-prefix "$folder/balanced80_qk_seeds3_beta15_f16384_repeat"
```

### Reuse the matching checkpoint and caches

Cell 10 saved the following three files with the same 16,384 coordinate
indices. Use them together when reusing the saved cues.

| Argument | File in `hopfield_experiment2/` |
| --- | --- |
| `--source` | `balanced80_qk_seeds3_beta15_f16384_checkpoint.pt` |
| `--cue-cache` | `balanced80_qk_seeds3_beta15_f16384_cue_cache.pt` |
| `--seed-cache` | `balanced80_qk_seeds3_beta15_f16384_seed_cache.pt` |

To verify the width, read `training_config.feature_size` in
`balanced80_qk_seeds3_beta15_f16384_training.json` or check that
`checkpoint["hopfield"]["feature_indices"].numel()` equals 16,384.
For a rerun, use its prefix consistently across all files.

### Compare one and five training seeds

[Open in Colab](https://colab.research.google.com/github/GuYijun01/hopfield-layers/blob/heterogeneous-memory/tests/vae_single_image_memory/compare_one_five_seeds.ipynb)
or [view the notebook](compare_one_five_seeds.ipynb). Use a fresh GPU
runtime and run the cells in order. The notebook looks in
`MyDrive/NEURO/hopfield_experiment2` for two inputs.

- `balanced80_qk_seeds3_beta15_f16384_cue_cache.pt` contains the original
  training cues and the 1,000 fixed validation cues.
- `balanced80_qk_seeds3_beta15_f16384_rerun_*_best_validation_checkpoint.pt`
  supplies the ten frozen experts, shared VAE initialization, coordinate
  indices and selected three-seed model at global update 5,332. The notebook
  recomputes its validation accuracy for comparison.

The first run trains on 5,000 cues and the second on 25,000 cues from the
same 5,000 training images. Both start with fresh, identically seeded query
and key projections. Both use 16,384 coordinates, 64-dimensional separate
projections, identity values, beta 15 and the same two-rate Adam schedule.
Each run selects its [best ten-digit checkpoint](#save-and-restore-the-best-ten-digit-retriever)
on global updates 4,801–5,400. The notebook checks the actual training
image IDs and seed assignments, verifies identical validation data and
reloads both selected models to reproduce their scores.

The original expanded three-seed cache is left untouched. The five-seed
run generates a fresh cache locally. Its fourth realization enters
training and the sixth is held out. The one-seed run has no held-out
seed. The comparison uses validation accuracy, with no test evaluation.
In each JSON report, the top-level `seed_variants` gives the actual training
count. The nested `training_config.seed_variants` retains the source
checkpoint's value of 3.

Steps 4b and 5b export each run separately, so an upload can be retried
without training again. Allow about 2.1 GB in Drive for both sets of
checkpoints and reports. Saving the optional five-seed cache adds about
1.64 GB. Step 6 saves a summary CSV, a per-digit CSV and a validation
plot with the same unique comparison name.

### Compare one and three cue seeds from fresh projections

[Open the paired comparison in Colab](https://colab.research.google.com/github/GuYijun01/hopfield-layers/blob/mnist-paired-seeds/tests/vae_single_image_memory/compare_one_three_seeds.ipynb)
or [view the notebook](compare_one_three_seeds.ipynb). Use a fresh GPU runtime.
The notebook reads the original `balanced80_qk_seeds3_beta15_f16384`
checkpoint, base cue cache and three-seed cache in
`MyDrive/NEURO/hopfield_experiment2`. It keeps the experts, VAE initialization,
coordinate order, 5,000 training images and 1,000 validation cues fixed.
Both conditions train fresh query and key projections. Each image's first
cue is shared. The three-seed model also trains on two additional cues.
The fourth cue per training image is a common held-out diagnostic.

Steps 1–4 run and summarize one matched pair with projection seed 42.
Optional Step 5 adds two pairs with projection seeds 43 and 44.
Compare the paired differences across all initializations. Validation
accuracy at the selected step measures performance. The largest decline
from an earlier high in steps 550–600 measures late instability, including
dips followed by recovery. Both runs have 5,400 full-batch updates.
The three-seed condition processes three times as many cues per update.

Two optional arguments in `train_balanced.py` support this comparison.

- `--projection-seed 42` controls the fresh Hopfield initialization. The
  default uses the original data seed. The data split and cue recipes keep
  their original seed. The report records a SHA-256 digest of the initial weights.
- `--save-replay-step 550` saves the ten-digit model, Adam state and Torch
  random states at global update 5,350 in `_replay_step550.pt`. The notebook
  replays updates 551–600 and checks the final weights and metrics against
  the corresponding new run. This check cannot recover the optimizer state
  of earlier experiments.

Each completed run exports selected and final inference checkpoints,
the replay file and a report pointing to the files. The large training
cues stay in the original caches. Keep the printed study ID for
`resume_id` after a disconnect. Use the same GPU type and software versions.
The summary and history CSVs contain the results needed for comparison.
The notebook never evaluates the official test set.

### Compare two cue seeds with the saved three-seed model

[Open the two-versus-three comparison in Colab](https://colab.research.google.com/github/GuYijun01/hopfield-layers/blob/mnist-paired-seeds/tests/vae_single_image_memory/compare_two_three_seeds.ipynb)
or [view the notebook](compare_two_three_seeds.ipynb). Use a fresh T4 GPU
runtime and run all cells. This follow-up trains **only two seeds**, with
fresh query and key weights at projection initialization 42. It checks
the starting weights against the saved three-seed run before training.
The default finds the latest matching `balanced80_1vs3_*_init42_seeds3_training.json`
at global update 5,332. To select a specific three-seed run, enter its
previous study ID in Step 1. The three-seed model stays unchanged.

The first two cached realizations give 10,000 training cues from the same
5,000 images. The trainer uses realization 3 for its built-in two-seed
diagnostic. The three-seed model trained on that realization, so the
comparison independently scores **both** selected checkpoints on realization
4. Selection uses the same separate 1,000 validation images as before.
Both models have the same 5,400 updates. Each two-seed update processes
one third fewer training cues. Actual elapsed time also depends on I/O
and validation.

Step 3b saves the two-seed weights, replay state and report under a
separate `balanced80_2vs3` prefix. A completed study can be reopened without
training again. Step 4 exports summary and history CSVs, shows the paired
validation errors and compares late declines over steps 550–600. The
adjustable 0.5 percentage point tolerance is a practical decision rule
for this initialization. It does not establish statistical equivalence.

### Investigate one-seed training instability

[Open the diagnostic in Colab](https://colab.research.google.com/github/GuYijun01/hopfield-layers/blob/heterogeneous-memory/tests/vae_single_image_memory/diagnose_one_seed.ipynb)
after exporting the one-seed run. Steps 1–4 read the report, selected and
final checkpoints and the original cue cache. They show when each loss
component changed, reproduce the recorded accuracies, count errors by
digit and compare the selected and final query and key projections.
Swapping projections is a diagnostic because the two matrices train together.

Optional Step 5 replays the projection updates from initialization using
the cached cues. It copies both the weights and Adam state after final-stage
update 550 and compares rates of 0.0003 and 0.0001 for the last 50 updates.
Check the control against the original trajectory before interpreting
the comparison. No test data is used and no checkpoints are changed.

### Save and restore the best ten-digit retriever

[Open in Colab](https://colab.research.google.com/github/GuYijun01/hopfield-layers/blob/heterogeneous-memory/tests/vae_single_image_memory/train_best_validation.ipynb) or
[view the notebook on GitHub](train_best_validation.ipynb).
The notebook verifies the three matching inputs above, repeats training
from the seeded projection initialization and loads the selected weights
for inference. The ten expert VAEs, source images and cached cues stay fixed.

| Stage | Global Adam updates | Eligible for selection |
| --- | ---: | :---: |
| Digit 0 alone | None | No |
| Add digits 1–8, 600 updates each | 1–4,800 | No |
| Add digit 9 and replay all ten digits | 4,801–5,400 | Yes |

With `--save-best-validation`, the trainer evaluates every final-stage update
even when `--log-every` is greater than one. Step 0 is a diagnostic. The
highest **validation cue accuracy** across steps 1–600 wins, with the
earliest step winning ties. Training and held-out-seed metrics are reported
separately. The test split is reserved for evaluation after selection.

For example, local step 535 corresponds to global update 5,335. The original
run logged that score without saving the corresponding matrices. A rerun
can select a different step, especially because the original log sampled
every fifth update.

To run from the repository root with Drive mounted, use the updated trainer
on `heterogeneous-memory`. The notebook pins the trainer to
[`f96255d`](https://github.com/GuYijun01/hopfield-layers/commit/f96255dbdfe6ae4050289d9aadebe1b1f35b89e3).
Use a fresh local output prefix for each run. **Step 3a** trains on the
Colab machine, then **Step 3b** exports the selected checkpoint, report and
final checkpoint to Drive once. Keep the runtime connected until the export
finishes. If an upload fails, retry Step 3b alone. The export skips identical
files and preserves conflicting files. The two original caches stay in place.

```bash
%%bash
set -eu
folder=/content/drive/MyDrive/NEURO/hopfield_experiment2
original="$folder/balanced80_qk_seeds3_beta15_f16384"
run="$(mktemp -d)/balanced80_qk_seeds3_beta15_f16384_rerun_$(date -u +%Y%m%dT%H%M%S%NZ)"
echo "$run"
python -m tests.vae_single_image_memory.train_balanced \
  --source "${original}_checkpoint.pt" \
  --cue-cache "${original}_cue_cache.pt" --seed-cache "${original}_seed_cache.pt" \
  --feature-size 16384 --seed-variants 3 --beta 15 \
  --projection-mode separate --value-projection identity \
  --images-per-digit 500 --validation-per-digit 100 \
  --hopfield-steps 600 --hopfield-lr 0.0005 \
  --lr-drop-after 300 --hopfield-lr-final 0.0003 \
  --save-best-validation --data-dir /content/mnist-data --device cuda \
  --output-prefix "$run"
```

| File suffix | Contents |
| --- | --- |
| `_best_validation_checkpoint.pt` | Inference checkpoint with the selected WQ and WK, coordinate indices, all ten expert memories, shared initialization, configuration and selection metrics. Omits the large training cue bank. |
| `_checkpoint.pt` | Regular checkpoint after the last update, including the training cues. |
| `_training.json` | Per-stage history and a `best_validation` record with `digits_seen`, `step`, `global_step` and the metrics for the selected update. |

If using the shell cell above, export the results in a separate Python cell.
The notebook already handles this in Step 3b.

```python
from pathlib import Path
from tests.vae_single_image_memory.train_balanced import export_completed_run

local_prefix = Path("paste the full local prefix printed by the shell cell here")
saved_prefix = Path("/content/drive/MyDrive/NEURO/hopfield_experiment2") / local_prefix.name
export_completed_run(local_prefix, saved_prefix)
```

The flag leaves the full training schedule intact. Omitting it preserves
the original logging and checkpoint behavior. Inference uses the file you
load explicitly. Both the notebook and the export cell set `saved_prefix`.

```python
import torch
from tests.vae_parameter_memory.hopfield import retriever_from_checkpoint

device = "cuda" if torch.cuda.is_available() else "cpu"
best_path = f"{saved_prefix}_best_validation_checkpoint.pt"
checkpoint = torch.load(best_path, map_location="cpu", weights_only=True)
model = retriever_from_checkpoint(checkpoint, device).eval()
WQ = model.query_encoder.weight.detach()
WK = model.key_encoder.weight.detach()
best = checkpoint["best_validation"]
print(best["global_step"], best["validation"]["cue_accuracy"], WQ.shape, WK.shape)
```

For batch evaluation, pass that same file to
`python -m tests.vae_single_image_memory.evaluate --checkpoint <path>`.
The evaluation report includes the selected step and validation metrics.

### Recover a completed stage

The trainer writes the local report and checkpoint before backing up a
stage. If an older Colab run stopped in `backup()` with Drive error 95, keep
the runtime connected. Use the matching local `_checkpoint.pt` and
`_training.json` from the same prefix. Drive may still have the preceding
stage or an incomplete file.

In the current notebook, set `resume_prefix` in Step 3a to the interrupted
local prefix. The equivalent CLI option is `--resume-prefix`. Recovery accepts
completed stages 1–9 and requires a new output prefix. The trainer checks
the settings, expert bank, coordinate indices and training cues before
loading the projection weights. Each stage starts a fresh Adam optimizer.
After stage 5 the next stage is 6, adding digit 5 at global update 2,401.
Selection still starts at global update 4,801.

**For the original notebook pinned to `3396e4a`**, insert these two cells
after the failed Step 3 in the same runtime. They use the variables and
temporary checkout created by that notebook. The first loads the updated
trainer, reads the interrupted settings and continues training locally.

```python
from argparse import Namespace
from importlib import reload

rev = "f96255dbdfe6ae4050289d9aadebe1b1f35b89e3"
subprocess.run(["git", "fetch", "-q", "--depth=1", url, rev], cwd=repo, check=True)
subprocess.run(["git", "checkout", "-q", "--detach", rev], cwd=repo, check=True)
trainer = reload(trainer)

cfg = json.loads(Path(f"{local_prefix}_training.json").read_text())["config"]
run_name = local_prefix.name + "_recovered"
recovered = root / run_name
cfg.update(resume_prefix=str(local_prefix), output_prefix=str(recovered), backup_prefix=None)
report = trainer.run(Namespace(**cfg))
```

Run the second cell to export. If the upload fails, retry only this cell.
Continue with Step 4 in the original notebook after the export succeeds.

```python
saved_prefix = folder / run_name
trainer.export_completed_run(recovered, saved_prefix)
print("Run name", run_name)
```

If the runtime has reset and no matching intermediate files remain, use the
[updated Colab notebook](https://colab.research.google.com/github/GuYijun01/hopfield-layers/blob/heterogeneous-memory/tests/vae_single_image_memory/train_best_validation.ipynb)
with the three original 16,384-coordinate inputs. Leave `resume_prefix`
unset to repeat training from the seeded initialization.

## Original five-update baseline

This separate experiment reuses the original VAE architecture, negative ELBO,
expert training, MNIST loaders, and Hopfield retriever. Expert VAE0 training
remains ten epochs by default, batch size 16, with validation-best checkpoints.
All experts and cue VAEs share one initialization. There is no weight or Adam
state carryover between cue episodes.

Training cues use five full batches of 16 distinct training images (80 per
block). Blocks are digit-homogeneous and disjoint within each pass; tails are
unused. Each cue is theta_after_5 minus theta_init. Sequential Hopfield replay,
delta keys, full-parameter outputs, and one softmax association are unchanged.
The main expert's first-five-update delta is saved for inspection only.

At test time, each official test image independently generates 80 variants:
40 equally spaced rotations in [-pi/4, pi/4], including endpoints; 20 horizontal
stretches; and 20 vertical stretches. Stretch factors range from 1.05 to 1.5.
Transforms are centered, use bilinear interpolation, retain a 28x28 canvas,
fill with black, and crop content outside the canvas. The original image is
not an extra 81st sample. The fixed order is rotations, horizontal stretches,
vertical stretches, partitioned into five batches of 16 and visited once.
A fresh VAE2 and Adam produce a delta cue after exactly five updates.
No label enters augmentation, VAE2, or Hopfield inference. Labels only score
retrieval. Every source image is processed independently in shuffled order;
all ten memories compete. Accuracy is per source image. Source-image
reconstruction BCE is an adaptation metric, not held-out reconstruction.
Training cues use distinct images while test cues use one image's augmentations;
this deliberate distribution change needs measurement, and no accuracy is claimed.

## Google Colab

From the repository root, with a GPU runtime selected:

```python
!python -m tests.vae_single_image_memory.train --device cuda
!python -m tests.vae_single_image_memory.evaluate --device cuda --test-limit 100
```

Omit `--test-limit 100` to evaluate all 10,000 test images (50,000 VAE updates).
For CPU use `--device cpu`. Both training and evaluation use batch size 16.
A short full-data-path smoke run can use `--epochs 1 --train-limit 100
--hopfield-steps 2` during training. This is not the default scientific run.

Outputs default to `work/vae_single_image_memory/`: `checkpoint.pt`,
`training.json`, and `evaluation.json`. Copy these to Google Drive before Colab
resets. Old 50-update checkpoints are rejected: train a new checkpoint here.
Optional `--save-cues` streams a separate cue/full-parameter file per image;
this costs about 12 GB for the complete test set, so it is off by default.

```bash
python -m unittest discover -s tests/vae_single_image_memory/tests -v
```

## Accuracy plots

See [results/README.md](results/README.md) for saving Colab evaluation results
and plotting a confusion matrix and per-digit accuracy. From the repository root:

```bash
python tests/vae_single_image_memory/results/plot_accuracy.py work/vae_single_image_memory/evaluation.json
```

To diagnose the original Hopfield projection with training/validation loss
curves while reusing the cached expert bank and training cues, see the
[diagnostic instructions](results/README.md#hopfield-trainingvalidation-curves-using-your-original-checkpoint).

## Matched single-image augmented training

The baseline `train.py` remains available for comparison. The entry point
`train_augmented.py` reuses its expert checkpoint and trains a fresh Hopfield
projection on single-image augmented cues. Pass `--augmentation legacy` to repeat
the original strong, fixed-order augmentation below. The current default is
`--augmentation mild`, described in the next section. Both profiles use the same
`augment_image` function and five-update VAE2 procedure as `evaluate.py`, which
automatically reads the profile from the checkpoint. Expert parameters, initialization, projection architecture,
loss, replay order, optimizer steps and learning rate are unchanged.

By default, the number of training cues per digit matches the source checkpoint.
Each new cue uses a different original image sampled from that digit's original
90% training split. This is a sampled subset, not a cue for every training image.
For example, 668 baseline cues become 668 single-source-image cues. Override
with `--cues-per-digit N` only for a separate cue-budget experiment. No original
image is duplicated within the training cue set. The remaining 10% split supplies
disjoint augmented validation sources. It previously selected expert checkpoints,
but never updates or selects Hopfield weights. Default validation cue counts
match the original diagnostic's full-block count (at least one per digit);
`--validation-cues-per-digit N` can increase the validation sample size.

In Colab, first mount Drive and pull the branch, then run from the repository root:

```python
SOURCE = "/content/hopfield-layers/work/vae_single_image_memory/checkpoint.pt"
OUTPUT = "/content/drive/MyDrive/NEURO/hopfield_experiment2/augmented_cues"

!python -m tests.vae_single_image_memory.train_augmented --source "{SOURCE}" --output-dir "{OUTPUT}" --device cuda --augmentation legacy
```

The source checkpoint is preserved. Outputs include `checkpoint.pt`,
`validation_cues.pt`, and `hopfield_training.json` with all ten replay stages.
The report also scores the frozen block-trained baseline on the exact same
augmented training/validation cue sets before refitting. Curves are recorded
during this actual new run:

```python
!python tests/vae_single_image_memory/results/plot_hopfield_training.py "{OUTPUT}/hopfield_training.json"

from IPython.display import Image, display
display(Image(filename=f"{OUTPUT}/hopfield_stage_10.png"))
```

Test with the existing evaluator. Keep the same `--seed` and `--test-limit` as
the baseline (default seed 123) to use the same original images, order and latent
sampling seeds. Only the saved Hopfield projection differs at inference:

```python
!python -m tests.vae_single_image_memory.evaluate --checkpoint "{OUTPUT}/checkpoint.pt" --output-dir "{OUTPUT}/test_1000" --device cuda --test-limit 1000 --seed 123
!python tests/vae_single_image_memory/results/plot_accuracy.py "{OUTPUT}/test_1000/evaluation.json"
display(Image(filename=f"{OUTPUT}/test_1000/evaluation_accuracy.png"))
```

The 1,000 test images already inspected are a comparison set, not an untouched
final test. Use validation results for subsequent choices and reserve fresh test
images or an independently held-out set for a final estimate.

## Mild, shuffled augmentation

The second augmentation setting keeps 80 views and five updates but uses:

- 40 equally spaced rotations spanning -15 to +15 degrees (endpoints included).
- 20 horizontal and 20 vertical axis scales spanning 0.9 to 1.1. Values below
  one compress the digit; values above one stretch it.
- A seeded random permutation of all 80 views before splitting into five batches
  of 16. Geometry remains deterministic; each episode seed chooses the ordering.

Canvas size, centering, bilinear interpolation and black background are unchanged.
The shuffle uses its own local random generator and does not consume the VAE's
latent-noise generator. Training, validation and test cue generation all use the
same profile and episode-seed convention. Source-image selection and cue budgets
match a legacy run from the same source checkpoint and command-line counts.

The profile and explicit geometry are saved as `augmentation_profile` and
`augmentation_config` in checkpoints, training/validation artifacts and evaluation
reports. Old checkpoints without those fields always retain legacy augmentation.
There is no evaluation override that silently switches an old projection to mild
cues; train a new projection for the mild run. Expert VAEs are reused unchanged.

In Colab after updating the checkout, use the original block-trained expert bank
as the source and a separate output directory (mount Drive first):

```python
SOURCE = "/content/hopfield-layers/work/vae_single_image_memory/checkpoint.pt"
MILD = "/content/drive/MyDrive/NEURO/hopfield_experiment2/augmented_mild"

!python -m tests.vae_single_image_memory.train_augmented --source "{SOURCE}" --output-dir "{MILD}" --device cuda --augmentation mild
!python tests/vae_single_image_memory/results/plot_hopfield_training.py "{MILD}/hopfield_training.json"

from IPython.display import Image, display
display(Image(filename=f"{MILD}/hopfield_stage_10.png"))

!python -m tests.vae_single_image_memory.evaluate --checkpoint "{MILD}/checkpoint.pt" --output-dir "{MILD}/test_1000" --device cuda --test-limit 1000 --seed 123
!python tests/vae_single_image_memory/results/plot_accuracy.py "{MILD}/test_1000/evaluation.json"
display(Image(filename=f"{MILD}/test_1000/evaluation_accuracy.png"))
```

## Same training images, different cue seeds

`diagnose_seeds.py` freezes an existing augmented-cue Hopfield checkpoint and
uses exactly its stored training source indices, targets and source order.
It neither resamples images nor updates Hopfield or expert weights. It compares:

1. The cached training cues, scored by the saved projection.
2. Cues regenerated from the same images using their original episode seeds.
3. Five repeated regenerations with new episode seeds by default.

Every new cue still starts from the same initialization with fresh Adam and uses
80 views in five batches of 16. Default `--vary both` changes the view permutation
and VAE latent noise; geometry stays fixed. `--vary shuffle` changes only view
ordering, and `--vary latent` changes only latent sampling. The legacy profile
has fixed ordering, so it supports only `latent` or `both`.

This diagnostic evaluates the final frozen network; the horizontal axis is a
seed condition, not an optimizer step. It records the exact training objective
(association CE plus normalized parameter MSE), both component losses, accuracy,
prediction agreement with cached cues, relative cue change and per-image results.
Scoring uses small chunks (default 64 cues) to reduce memory use without changing
the objective's equal weighting over source images. Minor floating-point
differences from full-batch reductions are possible.

For Colab, keep input/output on local storage to avoid mounted-Drive checkpoint
I/O errors. If necessary, copy the mild checkpoint back from Drive using
`shutil.copyfile`. From `/content/hopfield-layers` after pulling the branch:

```python
CHECKPOINT = "/content/augmented_mild_run/checkpoint.pt"
STABILITY = "/content/augmented_mild_seed_diagnostics"

!python -m tests.vae_single_image_memory.diagnose_seeds --checkpoint "{CHECKPOINT}" --output-dir "{STABILITY}" --device cuda --runs 5
!python tests/vae_single_image_memory/results/plot_seed_stability.py "{STABILITY}/seed_stability.json"

from IPython.display import Image, display
display(Image(filename=f"{STABILITY}/seed_stability.png"))
```

Original seeds are read from `cue_seeds` in newer checkpoints or reconstructed
from the existing `train_augmented.py` seed schedule for older ones; no retraining
is needed. Same-seed replay should closely match cached cues and loss. If it does
not, first check the dataset, software and device used for reproduction before
attributing differences to new seeds. A substantial loss increase with new seeds
would indicate sensitivity to the stochastic cue-generation trajectory. Stable
performance here alongside poor validation suggests the gap concerns unseen
source images instead. Seed runs are repeated paired measurements on the same
images, not independent new training or validation examples.

To isolate the two sources of randomness, repeat the command with `--vary shuffle`
and `--vary latent`, using separate output directories. No large cue files are
saved by this diagnostic; JSON and PNG can be copied to Drive afterward.

## Balanced transforms, per-update shuffle, and more source images

New files `balanced_cues.py` and `train_balanced.py` live in this same package.
No additional source or output directories are required. Prior experiments
remain available. The new 80-view pool has five equally sized families:

| Family | Views | Values |
| --- | ---: | --- |
| Rotation | 16 | Equally spaced from -10 to +10 degrees |
| Horizontal scale | 16 | Equally spaced from 0.90 to 1.10 |
| Vertical scale | 16 | Equally spaced from 0.90 to 1.10 |
| Uniform scale | 16 | Both axes together, equally spaced from 0.90 to 1.10 |
| Translation | 16 | All x/y combinations of {-2, -1, +1, +2} pixels |

Each family transforms the original image independently. Transforms are centered,
use bilinear interpolation and black background, and retain a 28x28 canvas.
Translation limits are per axis, so diagonal displacement can exceed two pixels.

Before **each** of the five VAE2 updates, make a fresh random permutation of the
entire pool and take its first 16 views. There are no duplicate indices within a
batch. Views can repeat across batches, and some pool members can be unused.
This is per-update resampling, not a single shuffled pass over all 80 views.
The same seed-controlled procedure runs in training, validation and testing.
VAE2 parameters and Adam state reset for every source image, with the same
negative-ELBO objective and five updates. No new expert VAE training is required.

Defaults are **500 distinct training sources per digit (5,000 cues)** and
**100 validation sources per digit (1,000 cues)**, sampled from the original
90/10 split. Override `--images-per-digit N` (`0` uses every training source)
and `--validation-per-digit N`. A sample-capped expert checkpoint must have
enough images in its original splits for the requested counts. Validation images
previously selected the expert checkpoints. They supply no gradients and
select the Hopfield checkpoint only with `--save-best-validation`.

The original balanced run uses a shared 2,048-to-64 projection, all seen
memories, full-batch optimizer steps, and the same CE plus normalized
parameter-MSE loss. For memory deltas A, association weights alpha and
one-hot targets y, the MSE numerator is
`(alpha-y) @ (A @ A.T / D) @ (alpha-y).T` per cue. The implementation uses the
small memory Gram matrix rather than materializing a B-by-D retrieved tensor.
Only the selected cue coordinates need caching because the original projection
uses those coordinates. The full expert memories are preserved for inference.
Tests compare both loss and encoder gradients against explicit full-parameter
retrieval. This is an algebraic computation change, not a new model or loss.

### Colab

After mounting Drive and updating the repository in your separate setup cells,
restore a completed expert or mild checkpoint to local storage. Reuse the
`CHECKPOINT` variable from your restoration cell (for example,
`/content/augmented_mild_run/checkpoint.pt`). Use prefixes in existing directories; commands do not create
experiment folders:

```python
%cd /content/hopfield-layers
!git pull origin heterogeneous-memory

PREFIX = "/content/balanced80"
BACKUP = "/content/drive/MyDrive/NEURO/hopfield_experiment2/balanced80"

!python -m tests.vae_single_image_memory.train_balanced --source "{CHECKPOINT}" --output-prefix "{PREFIX}" --backup-prefix "{BACKUP}" --device cuda
```

The local files are `balanced80_cue_cache.pt`, `balanced80_checkpoint.pt` and
`balanced80_training.json`. The backup prefix creates the same filenames in your
existing `hopfield_experiment2` folder, without a new subfolder. Cue caches are
saved and optionally backed up after each completed digit. On interruption,
restore the saved cache to the local prefix and rerun the same command; completed
cue generation is reused after checking its settings and expert-bank fingerprint.
Hopfield optimization restarts from the same seeded initialization using the
cache. Prefixes with incompatible existing caches are rejected.

```python
!python tests/vae_single_image_memory/results/plot_hopfield_training.py "{PREFIX}_training.json" --output "{PREFIX}_training.png"

from IPython.display import Image, display
display(Image(filename=f"{PREFIX}_training.png"))

!python -m tests.vae_single_image_memory.evaluate --checkpoint "{PREFIX}_checkpoint.pt" --output-prefix "{PREFIX}" --device cuda --test-limit 1000 --seed 123
!python tests/vae_single_image_memory/results/plot_accuracy.py "{PREFIX}_evaluation.json" --output "{PREFIX}_accuracy.png"
display(Image(filename=f"{PREFIX}_accuracy.png"))
```

The evaluator selects the balanced per-update sampler from checkpoint metadata;
older checkpoints keep their original sampler. Balanced checkpoints cache
`cue_features` rather than full `cues` and are not inputs to the older
`diagnose_seeds.py`. Full VAE parameters are still retrieved at test time.
Plot and evaluation files can be copied to Drive using `shutil.copyfile` after
completion. No accuracy improvement is assumed before measurement.

### Two-phase Hopfield learning rate

To use 600 updates per trained digit stage, with updates 1–300 at 0.001 and
301–600 at 0.0003, pass `--hopfield-steps 600 --hopfield-lr 0.001
--lr-drop-after 300 --hopfield-lr-final 0.0003`. The rate changes in place:
Adam moments and its step counter continue through the boundary. The schedule
restarts for each arriving digit, with a fresh Adam optimizer as before.
The trivial one-memory stage still skips optimizer updates.

The schedule is stored in the JSON and checkpoint. History records the rate
used for each logged update and always includes updates 300 and 301. The plot
marks the rate switch. Without these two new schedule flags, training retains
its constant-rate behavior.

Reuse the exact existing cue cache with a different output prefix to preserve
your original results. No expert training or cue regeneration is needed. After
updating the repository, run (restore these two input files locally if needed):

```python
SOURCE = "/content/balanced80_checkpoint.pt"
CACHE = "/content/balanced80_cue_cache.pt"
SCHEDULED = "/content/balanced80_600"
BACKUP = "/content/drive/MyDrive/NEURO/hopfield_experiment2/balanced80_600"

!python -m tests.vae_single_image_memory.train_balanced --source "{SOURCE}" --cue-cache "{CACHE}" --output-prefix "{SCHEDULED}" --backup-prefix "{BACKUP}" --device cuda --hopfield-steps 600 --hopfield-lr 0.001 --lr-drop-after 300 --hopfield-lr-final 0.0003
!python tests/vae_single_image_memory/results/plot_hopfield_training.py "{SCHEDULED}_training.json" --output "{SCHEDULED}_training.png"

from IPython.display import Image, display
display(Image(filename=f"{SCHEDULED}_training.png"))
```

Defaults assume the previous 500 training and 100 validation sources per digit.
If your original cache used different source counts, pass those same counts.
As in other balanced runs, optimization starts from the shared seeded projection
and replays all digits. It does not append updates to the old final checkpoint.
Files are written under new prefixed names in existing directories.

### Separate query and key projections

Pass `--projection-mode separate` to learn independent Wq and Wk. The original
separate-projection run mapped the same 2,048 coordinates into 64 dimensions
with 262,144 learned weights and beta=20. The [cosine reference run](#cosine-reference-run)
uses 16,384 coordinates and beta=15. Both normalize the projected queries and
keys before the cosine softmax and use full memory deltas as identity values.

Wq and Wk start with the same seeded values as the shared baseline but have
independent parameter storage and Adam moments. Their gradients differ and they
can diverge during training. This preserves starting predictions while removing
the weight-sharing constraint. `--projection-mode shared` remains the default
for previous commands. Checkpoints record the mode and evaluation automatically
constructs the correct architecture. Older checkpoints default to shared mode.

Reuse the existing balanced cue cache and the same 600-update learning-rate
schedule. This retrains the projection stages from the seeded initialization;
it does not continue optimization from the old final projection. No expert VAE
training or cue regeneration is needed. No new folders are created:

```python
%cd /content/hopfield-layers
!git pull origin heterogeneous-memory

SOURCE = "/content/balanced80_checkpoint.pt"
CACHE = "/content/balanced80_cue_cache.pt"
SEPARATE = "/content/balanced80_qk"
BACKUP = "/content/drive/MyDrive/NEURO/hopfield_experiment2/balanced80_qk"

!python -m tests.vae_single_image_memory.train_balanced --source "{SOURCE}" --cue-cache "{CACHE}" --output-prefix "{SEPARATE}" --backup-prefix "{BACKUP}" --projection-mode separate --device cuda --hopfield-steps 600 --hopfield-lr 0.001 --lr-drop-after 300 --hopfield-lr-final 0.0003
!python tests/vae_single_image_memory/results/plot_hopfield_training.py "{SEPARATE}_training.json" --output "{SEPARATE}_training.png"

from IPython.display import Image, display
display(Image(filename=f"{SEPARATE}_training.png"))

!python -m tests.vae_single_image_memory.evaluate --checkpoint "{SEPARATE}_checkpoint.pt" --output-prefix "{SEPARATE}" --device cuda --test-limit 1000 --seed 123
```

Restore the two input files from Drive if local storage was reset. Separate
outputs preserve the previous shared-projection checkpoint and loss curves.

### Train across seed realizations of the same images

Use `--seed-variants 3` with an existing balanced cue cache. The first training
variant is copied directly from that cache. Two more cues are generated per
original training image, changing both the per-update shuffle and VAE latent
noise seed. A fourth cue seed is reserved for diagnosis on those same images.
Each realization independently resets VAE2 and Adam, builds the unchanged
80-view pool, and performs exactly five updates of sixteen views.

With the current image counts, the banks are:

| Bank | Original images | Cue realizations | Used for gradients |
| --- | ---: | ---: | --- |
| Training | Same 5,000 | 15,000 (three per image) | Yes, full-batch average |
| Held-out seed | Same 5,000 training images | 5,000 (fourth seed) | No |
| Validation | Same 1,000 held-out images | Same 1,000 cached cues | No |

Training minimizes the equally weighted mean CE-plus-normalized-parameter-MSE
over all image/seed pairs. Every source image has the same number of training
realizations. No held-out seed enters an optimizer update, early stopping, or
checkpoint selection. Source-image order and targets are preserved. Geometry,
expert memories and inference are unchanged: testing still uses a single cue
and five VAE updates per original image. This experiment does not average
multiple cues at test time.

Additional training seeds are original_seed+10,000,000 and
original_seed+20,000,000. The diagnostic seed is original_seed+30,000,000.
Both independent random generators receive the chosen episode seed. The seed
offset roles and original source indices are saved with the cache. Training and
held-out seed values are disjoint for the current MNIST seed schedule.

When seed-variants is greater than one, omitted projection-mode and learning-rate
schedule options inherit the source checkpoint's actual settings. This preserves
separate Wq/Wk and whichever 600-step, two-rate schedule you previously used.
Explicit flags still override those settings. Existing single-seed commands
retain their prior defaults. Hopfield optimization starts from the same seeded
initial projection and replays all digits; it does not continue the old final
weights. The frozen source model is also scored on the new banks before training,
including its original cached training cues as a reference.

After your existing mount, clone/update and checkpoint-restoration cells:

```python
%cd /content/hopfield-layers
!git pull origin heterogeneous-memory

SOURCE = "/content/balanced80_qk_checkpoint.pt"
CACHE = "/content/balanced80_qk_cue_cache.pt"
MULTI = "/content/balanced80_qk_seeds3"
BACKUP = "/content/drive/MyDrive/NEURO/hopfield_experiment2/balanced80_qk_seeds3"

!python -m tests.vae_single_image_memory.train_balanced --source "{SOURCE}" --cue-cache "{CACHE}" --output-prefix "{MULTI}" --backup-prefix "{BACKUP}" --seed-variants 3 --device cuda
!python tests/vae_single_image_memory/results/plot_hopfield_training.py "{MULTI}_training.json" --output "{MULTI}_training.png"

from IPython.display import Image, display
display(Image(filename=f"{MULTI}_training.png"))
```

Adjust the input filenames if your current separate-projection run uses another
prefix. The default source counts remain 500 training/100 validation per digit;
pass the original counts if your base cache used different ones.

The plot includes training, same-images/held-out-seed, and unseen-image validation
curves for loss components and accuracy. A closing held-out-seed gap indicates
better robustness to cue-generation randomness; the unseen-image curve separately
measures handwriting generalization. Seed realizations of one image are correlated
examples, not additional independent handwriting samples.

The new prefixed `_seed_cache.pt` file holds the additional realizations and is
saved/backed up after each completed digit/seed role. The first run generates
15,000 new cues: 10,000 additional training cues plus 5,000 held-out-seed cues.
Existing expert weights, original cues and validation cues are reused. Rerunning
with the same prefix resumes completed seed roles automatically. After a runtime
reset, restore `_cue_cache.pt` and `_seed_cache.pt` from Drive to their local
prefix and rerun. Alternatively pass `--seed-cache` to reuse a saved expanded
cache with another output prefix. No new directories are created.

### Finish the seed comparison

After all ten multi-seed stages finish, compare the frozen source model and the
new model on the identical training, held-out-seed and validation cue banks.
All necessary baseline scores are already in the training report, so this
summary requires neither new cue generation nor another model run:

```python
!python tests/vae_single_image_memory/results/compare_seed_training.py "{MULTI}_training.json"
display(Image(filename=f"{MULTI}_seed_comparison.png"))
```

The command prints accuracy, total loss and accuracy change in percentage points,
and saves `_seed_comparison.json` plus `_seed_comparison.png`. It checks completion
and reports whether projection mode and learning-rate schedule matched the source.
The training-bank baseline includes two variants that the original single-seed
model did not train on; improvements on that bank alone do not establish
generalization. Focus on the held-out-seed and unseen-image validation rows.
The original source model's cached training score is retained separately in the
summary JSON. A held-out-seed gain with no validation gain indicates better seed
robustness without improved new-handwriting generalization. Both gains would
support an improvement on these two evaluated conditions. No cue-generation
method, source image, or test-time update budget is changed by this summary.

### Compare training at beta 20 and 40

From the repository root in Colab, after mounting Drive and defining
`CHECKPOINT`, `CACHE`, and `SEED_CACHE` for the completed three-seed baseline,
run the cell below. Each arm initializes the separate query and key projections
from the same seed, keeps the ten VAEs fixed, and uses the same cue caches and
optimizer schedule. Each checkpoint stores its training beta for evaluation.
For simultaneous training, use one Colab runtime per arm and set `betas` to
`(20,)` in one and `(40,)` in the other.

```python
import json
import subprocess
import sys
from pathlib import Path

betas = (20, 40)
for beta in betas:
    name = f"balanced80_qk_seeds3_beta{beta}"
    prefix = Path("/content") / name
    subprocess.run([
        sys.executable, "-m", "tests.vae_single_image_memory.train_balanced",
        "--source", str(CHECKPOINT), "--cue-cache", str(CACHE),
        "--seed-cache", str(SEED_CACHE), "--seed-variants", "3",
        "--projection-mode", "separate", "--value-projection", "identity",
        "--beta", str(beta), "--device", "cuda",
        "--output-prefix", str(prefix),
        "--backup-prefix", str(Path(CHECKPOINT).parent / name),
    ], check=True)
    report = json.loads(Path(f"{prefix}_training.json").read_text())
    final = report["stages"][-1]["history"][-1]
    print(beta, {split: final[split] for split in ("validation", "heldout_seed")})
```

Compare final-stage cue accuracy and normalized parameter MSE on unseen
validation images. The held-out-seed metrics measure generalization to new
cue-generation randomness on the original training images.

### Reversible block-diagonal values

`hflayers/block_values.py` adds an invertible Wv without constructing a dense
150139-by-150139 matrix. The default block width is 16. Each block is I+L,
where L is strictly lower triangular, has entries bounded by 0.25/(b-1), and
has trainable parameters. Diagonal entries stay exactly one. Every block remains
invertible after any parameter update, with condition number at most 5/3.
The partial final block is masked correctly. Encoding and triangular solves
use float64; restored VAE parameters return to their original dtype.

Queries/keys retain the existing delta preprocessing and Wq/Wk. Values are
Wv times the **full absolute expert parameters** Y. After the soft association,
triangular solves apply the current Wv inverse. Thus the decoded result is
Wv^-1 Wv Y alpha = Y alpha, up to numerical error. A one-hot association
restores that expert; a soft association restores the weighted expert mixture.
The inverse does not turn a soft mixture into a single original expert.

This is an equivalence control. Exact reversal cancels Wv from the existing
full-parameter loss, so its analytical learning gradient is zero. Wv parameters
are available to autograd/Adam during full training, but any tiny gradients or
movement should be floating-point residuals, not useful learning. No auxiliary
objective or value-space loss has been added. The report records round-trip
errors, Wv gradient norm and Wv parameter movement. Compact training includes
the encode/decode path in autograd via decoded expert-bank Gram matrices, so
it avoids materializing a 15000-by-150139 retrieved tensor.

First attach Wv to the trained three-seed baseline and verify it **without
retraining**. The control copies Wq/Wk exactly and compares the same cached
training, held-out-seed and validation banks. It does not regenerate cues:

```python
%cd /content/hopfield-layers
!git pull origin heterogeneous-memory

SOURCE = "/content/balanced80_qk_seeds3_checkpoint.pt"
CACHE = "/content/balanced80_qk_seeds3_cue_cache.pt"
SEEDS = "/content/balanced80_qk_seeds3_seed_cache.pt"
WV = "/content/balanced80_blockwv"
BACKUP = "/content/drive/MyDrive/NEURO/hopfield_experiment2/balanced80_blockwv"

!python -m tests.vae_single_image_memory.block_value_control --source "{SOURCE}" --cue-cache "{CACHE}" --seed-cache "{SEEDS}" --output-prefix "{WV}" --backup-prefix "{BACKUP}" --value-block-size 16 --device cuda
```

The printed association/prediction comparisons should match the source, and
expert/soft-mixture round-trip errors should be near float64 precision. It saves
`balanced80_blockwv_checkpoint.pt` and `balanced80_blockwv_value_control.json`.
The checkpoint records the value-map type, size and seed, and the existing
evaluator automatically rebuilds the map and reverses it before VAE restoration.
Old checkpoints retain identity values. No new folders are created.

If a full optimization control is desired, use a different file prefix and
add `--value-projection block_diagonal --value-block-size 16` to
`train_balanced`, reusing both cue caches and `--seed-variants 3`. The source
projection mode and learning-rate schedule are inherited as before. Exact
reversal predicts the same model function; optimization differences from
floating-point arithmetic should not be interpreted as evidence that Wv adds
representational capacity. A meaningful learned-value experiment would require
changing the reconstruction requirement or training objective.
