# MNIST parameter memory experiments

The [single-image cosine reference run](vae_single_image_memory/README.md#cosine-reference-run)
uses **16,384 of 150,139 VAE coordinates** for both queries and keys. Its two
independent 64-dimensional projections have **2,097,152 trainable weights**.
The ten expert VAEs stay frozen. The run reached **88.30% validation accuracy**
at step 600 with beta=15. See the
[matching checkpoint and caches](vae_single_image_memory/README.md#reuse-the-matching-checkpoint-and-caches)
to reuse the saved run.

## Current MNIST seed policy

Use **42** to initialize the Hopfield query and key projections in future
experiments. Keep both selected checkpoints. The cue seed count below is
the number of cue realizations per training image.

| Cue seeds per image | Use | Selected global step | Best validation | Final validation |
| ---: | --- | ---: | ---: | ---: |
| 2 | [Test with λ = 0.01](vae_single_image_memory/README.md#two-seed-testing-model) | 5,348 | 87.70% | 87.50% |
| 3 | Baseline with λ = 1 | 5,332 | 88.70% | 88.30% |

The [paired comparison](https://github.com/GuYijun01/hopfield-layers/blob/mnist-paired-seeds/tests/vae_single_image_memory/compare_two_three_seeds.ipynb)
used the same 5,000 training images and 1,000 validation cues. Two seeds
reduce the training cues per update from 15,000 to 10,000. The original
λ = 1 two-seed checkpoint remains available at step 5,061 (87.10% validation).

**Retire the five-seed model from future runs.** Its best validation
accuracy was 89.20%, a gain of only 0.50 percentage points over three
seeds for 10,000 additional training cues per full ten-digit update.

## Compare one and five training seeds

[Open the historical comparison in Colab](https://colab.research.google.com/github/GuYijun01/hopfield-layers/blob/heterogeneous-memory/tests/vae_single_image_memory/compare_one_five_seeds.ipynb)
to reproduce the earlier one- and five-seed runs. The notebook verifies
the saved three-seed reference and scores every model on the same 1,000
validation cues. See the [input files and outputs](vae_single_image_memory/README.md#compare-one-and-five-training-seeds).

## Save the best ten-digit retriever

[Open the step-by-step Colab notebook](https://colab.research.google.com/github/GuYijun01/hopfield-layers/blob/heterogeneous-memory/tests/vae_single_image_memory/train_best_validation.ipynb)
to repeat the cosine run with `--save-best-validation`. The trainer checks
validation cue accuracy after every update with all ten experts present
(global updates 4,801–5,400). Use `<prefix>_best_validation_checkpoint.pt`
for inference. The regular `<prefix>_checkpoint.pt` keeps the final weights.
See [selection and restoration](vae_single_image_memory/README.md#save-and-restore-the-best-ten-digit-retriever)
for the command, tie rule and weight-loading code. Step 3a trains locally
and Step 3b exports the results to Drive once. For an interrupted backup,
see [recover a completed stage](vae_single_image_memory/README.md#recover-a-completed-stage).

## Python files for cosine retrieval

The entry point is `python -m tests.vae_single_image_memory.train_balanced`
from the repository root. The table follows the completed run at
[`c31c3b4`](https://github.com/GuYijun01/hopfield-layers/commit/c31c3b4616596f56340c0b9f6332c576c7dc3b6e).

| File | Role in the run |
| --- | --- |
| [`tests/vae_single_image_memory/train_balanced.py`](vae_single_image_memory/train_balanced.py) | Runs sequential replay. `CompactObjective` computes cosine associations, cross-entropy and normalized full-parameter MSE. |
| [`hflayers/modern.py`](../hflayers/modern.py) | Defines `ModernHopfield`, the shared coordinate indices, query and key projections, and full-vector readout. |
| [`tests/vae_parameter_memory/hopfield.py`](vae_parameter_memory/hopfield.py) | Builds and reloads the retriever and restores absolute VAE parameters after retrieval. |
| [`tests/vae_parameter_memory/vae.py`](vae_parameter_memory/vae.py) | Defines the VAE shared by experts and cue generators, its loss and parameter serialization. |
| [`tests/vae_parameter_memory/data.py`](vae_parameter_memory/data.py) | Loads MNIST images for the saved source indices. |
| [`tests/vae_single_image_memory/balanced_cues.py`](vae_single_image_memory/balanced_cues.py) | Builds 80 views of one image and resamples 16 views per update. |
| [`tests/vae_single_image_memory/cues.py`](vae_single_image_memory/cues.py) | Resets VAE2 and Adam, runs five updates and returns the full parameter change. |
| [`tests/vae_single_image_memory/seed_variants.py`](vae_single_image_memory/seed_variants.py) | Selects cue coordinates and assembles training, validation and held-out-seed banks. |
| [`tests/vae_single_image_memory/evaluate.py`](vae_single_image_memory/evaluate.py) | Validates the source checkpoint. Also provides single-image inference. |
| [`tests/vae_single_image_memory/augment.py`](vae_single_image_memory/augment.py) | Resolves the augmentation profile used in checkpoint validation. |

The imports also load four package `__init__.py` files, `hflayers/activation.py`,
`hflayers/functional.py`, `hflayers/block_values.py`,
`tests/vae_parameter_memory/evaluate.py` and `tests/vae_parameter_memory/cues.py`.
The reference run uses identity values, so the optional block-diagonal value
projection stays disabled.

## Related experiments

- [VAE parameter memory](vae_parameter_memory/README.md) describes expert training and the earlier 50-update block cues.
- [Effective-energy Hopfield](effective_energy_hopfield/train_compare_beta15.ipynb) compares a separate raw dot-product retriever with the cosine model.
- [Single-image evaluation and plots](vae_single_image_memory/results/README.md) covers test-set reporting.
