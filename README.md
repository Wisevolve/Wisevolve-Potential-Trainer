# Wisevolve Potential Trainer (WPT)

Wisevolve Potential Trainer (WPT) is **CUDA-native software** for training and evaluating neuroevolution potentials (NEP) and neuroevolution potentials with dynamic charges (qNEP) on a single NVIDIA GPU.

## Paper

Hekai Bu and Zheyong Fan. [*Wisevolve Potential Trainer: Sub-Hour Training of NEP and qNEP Models on a Single GPU*](https://arxiv.org/abs/2612.21088). arXiv:2612.21088 (2026).

## Key features

- Analytical gradients and AdamW updates on the GPU.
- NEP4 and all three qNEP4 modes, including support for Born effective charges.
- Single-stage and multi-stage training, prediction and export of model parameters for SNES fine-tuning.

## Installation

Linux x86-64 binaries are available from [GitHub Releases](https://github.com/Wisevolve/Wisevolve-Potential-Trainer/releases).

Choose the first build in the table that matches your GPU compute capability, NVIDIA driver and glibc version. A separate CUDA Toolkit installation is not required.

| Build | CUDA | Minimum NVIDIA driver | Minimum glibc | GPU compute capabilities targeted |
|---|---|---|---|---|
| Modern | 13.2 | R580 | 2.28 | 7.5, 8.0, 8.6, 8.9, 9.0, 10.0, 12.0 |
| Compatible | 12.8 | 525.60.13 | 2.28 | 7.0, 7.5, 8.0, 8.6, 8.9, 9.0, 10.0, 12.0 |
| Legacy | 12.4 | 525.60.13 | 2.17 | 6.0, 6.1, 7.0, 7.5, 8.0, 8.6, 8.9, 9.0 |

The NVIDIA driver must also support your GPU model. We recommend **Modern** whenever compatible.

Extract the archive to access `wpt`, `README.md` and `LICENSE`.

## Quick start

Create a fresh run directory. Place your training data in `train.xyz` and optionally add `test.xyz` for validation. Use extended XYZ with a fully periodic cell, element symbols, positions (Å), total energy (eV) and forces (eV/Å).

### Single-stage training

Save the following example as `nep.in` for an oxygen–hydrogen dataset. It fits energies and forces without requiring virial labels.

```text
type 2 O H
version 4
model nep
cutoff 6 4
n_max 4 4
basis_size 4 4
l_max 4 1 0
neuron 30

epoch 800
batch 8
optimizer adamw 0.01 0.003
lambda_e 0.01
lambda_f 1
lambda_v 0
```

### Two-stage training

Use this alternative `nep.in` when your dataset also includes virials or stresses. Stage 1 emphasizes forces. Stage 2 is scheduled to begin at epoch 401. It lowers the learning rate and gives more weight to energies and virials. The model parameters and optimizer state carry over.

```text
type 2 O H
version 4
model nep
cutoff 6 4
n_max 4 4
basis_size 4 4
l_max 4 1 0
neuron 30

epoch 800
total_stage 2

stage1 1
batch 8
optimizer adamw 0.01 0.003
lambda_e 0.01
lambda_f 1
lambda_v 0.01

stage2 401
batch 8
optimizer adamw 0.001 0.003
lambda_e 1
lambda_f 0.05
lambda_v 0.2
```

### Run WPT

After saving the chosen example as `nep.in`, change to the run directory, replace `/path/to/wpt` with the extracted executable's path and run the following command.

```bash
/path/to/wpt > wpt.log
```

Check for `Finished running WPT.` near the end of `wpt.log`. For typical fits, aim for 50–500 updates per epoch. With 1,250 configurations, `batch 8` gives 157 updates.

| Output | What to use it for |
|---|---|
| `loss.out` | Inspect training and validation metrics and the learning rate. |
| `nep.txt` | Evaluate the final model. |
| `best_nep.txt` | Evaluate the model with the lowest training data loss in the last stage. |
| `best_nep.fine_tune.restart` | Initialize SNES fine-tuning with the best parameters and σ = 0.01. This file cannot resume WPT training. |

### Prediction with a trained model

In a new directory, copy `best_nep.txt` as `nep.txt` and place the labeled evaluation data in `train.xyz`. For either O–H example, use the following `nep.in`.

```text
type 2 O H
version 4
model nep
cutoff 6 4
n_max 4 4
basis_size 4 4
l_max 4 1 0
neuron 30

prediction 1
batch 32
```

Run the same command. Compare predictions with reference values in `energy_train.out` and `force_train.out`. The `_train` suffix follows the input filename even in prediction mode.

## Pretrained model

**NEP89-WPT** covers 89 elements and was trained on an expanded dataset of 612,126 configurations.

- [Download the potential file, `nep89-wpt.txt`](https://raw.githubusercontent.com/Wisevolve/Wisevolve-Potential-Trainer/main/models/NEP89-WPT/nep89-wpt.txt)
- [Browse the NEP89-WPT model directory](https://github.com/Wisevolve/Wisevolve-Potential-Trainer/tree/main/models/NEP89-WPT)
- [View the Matbench Discovery evaluation results](https://github.com/Wisevolve/Wisevolve-Potential-Trainer/releases/tag/NEP89-WPT-Matbench-v1.0)

### Prediction with NEP89-WPT

Save the downloaded model as `nep.txt` in a fresh directory. Add labeled evaluation data as `train.xyz` and save the following as `nep.in`. Keep the full element list in this order even if your structures contain only a few elements.

```text
model nep
version 4
type 89 H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn Ga Ge As Se Br Kr Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe Cs Ba La Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu Hf Ta W Re Os Ir Pt Au Hg Tl Pb Bi Ac Th Pa U Np Pu
zbl 2
cutoff 6 5
n_max 8 8
basis_size 8 8
l_max 4 1 0 1 1 1 1
neuron 80
prediction 1
batch 32
```

Run the same command as above. Reduce `batch` if GPU memory is limited.

## Citations

**WPT.** If you use WPT for training or prediction, please cite the [WPT paper](#paper) by Hekai Bu and Zheyong Fan (2026), [arXiv:2612.21088](https://arxiv.org/abs/2612.21088).

**NEP89-WPT.** If you use the pretrained NEP89-WPT potential, please cite both the [WPT paper](#paper), which introduces this model, and the original NEP89 paper below.

Ting Liang et al. [*NEP89: universal neuroevolution potential for inorganic and organic materials across 89 elements*](https://doi.org/10.1038/s43588-026-01009-6). Nature Computational Science **6**, 789–801 (2026).

## License

WPT is proprietary software. The Wisevolve Potential Trainer Proprietary Software License Agreement permits research, education and commercial computation at no charge. You may sell or license models you train without paying royalties to Wisevolve. See the bundled `LICENSE` for the full terms, including restrictions on redistribution and third-party services.

Copyright © 2026 Wisevolve. All rights reserved.

## Input parameters

### Model

| Keyword | Default | Meaning |
|---|---|---|
| `type` | Required | Number of elements followed by their symbols in model order |
| `version` | `4` | NEP version |
| `model` | `nep` | Ordinary NEP or one of `qnep1`, `qnep2`, `qnep3` |
| `cutoff` | `8 4` | Radial and angular cutoff radii in Å |
| `n_max` | `6 6` | Maximum radial and angular descriptor indices |
| `basis_size` | `6 6` | Maximum radial and angular basis orders |
| `l_max` | `4 1 0` | Three-body order (fixed at `l_max=4`), followed by flags for q₂₂₂ and q₁₁₁₁. Keep q₁₁₁₁ off. Optional q₁₁₂, q₁₂₃, q₂₃₃ and q₁₃₄ flags default to 0. |
| `neuron` | `30` | Number of neurons in the hidden layer |
| `zbl` | Off | Outer cutoff in Å for short-range ZBL repulsion (1–4 Å) |
| `use_typewise_cutoff_zbl` | Off | Enable element-dependent ZBL cutoffs. The factor defaults to 0.7 when enabled. |

All qNEP modes include reciprocal-space Ewald interactions. `qnep1` adds
the real-space term and self correction. `qnep2` uses only the reciprocal
term. `qnep3` adds only the self correction to the reciprocal term.

### Training

Defaults apply to a single stage and stage 1 unless indicated. For multiple
stages, place `total_stage` before any batch, optimizer, loss or scheduler settings.

| Keyword | Default | Meaning |
|---|---|---|
| `epoch` | `800` | Maximum epochs across all stages |
| `total_stage` | `1` | Number of training stages |
| `stage1`, `stage2`, … | First stage starts at 1 | Start epoch of each stage. Specify all starts in increasing order for explicit stages. |
| `batch` | `32` | Target number of configurations per batch. Prediction requires a positive integer. In an explicit training stage, `batch full` gives one optimizer update per epoch. |
| `optimizer` | `adamw 0.01 0.003` | Optimizer, learning rate and weight decay. Stage 2 starts at 0.001 by default. |
| `lr_scheduler` | `plateau 0.7 15 0.0003 1e-5` | Reduction factor, patience in epochs, relative improvement threshold and minimum learning rate |
| `ema` | `0.99` | Parameter averaging decay for evaluation and export. Use 0 to disable averaging. |
| `lambda_e`, `lambda_f`, `lambda_v` | `0.01`, `1`, `0.01` | Energy, force and virial loss weights. Stage 2 defaults to `1/0.05/0.2` (E/F/V). |
| `lambda_q`, `lambda_z` | `0.1`, `0.5` | Total-charge and BEC loss weights for qNEP |
| `lambda_shear` | `1` | Relative weight of shear virial components |
| `type_weight` | `1` per element | Force weights in the order given by `type` |
| `grad_seed` | `1234567` | Random seed for training |
| `shuffle_batches` | `0` | Set to 1 to shuffle batch order |

### Evaluation and output

| Keyword | Default | Meaning |
|---|---|---|
| `prediction` | `0` | 0 trains a model. 1 evaluates `nep.txt`. |
| `print_interval` | `1` | Epochs between training reports |
| `test_print_interval` | 10 × `print_interval` | Validation interval in epochs. Both reporting intervals must be due. Set to 0 for first and final epochs only. |
| `test_batch_size` | Largest balanced `train.xyz` batch | Configurations per validation batch. Set to 0 for the entire set. |
| `test_streaming` | `0` | Set to 1 to load validation batches on demand and reduce GPU memory use. |
| `save_potential` | `0` | Save `nep.txt` and `best_nep.txt` every N epochs. Set to 0 to disable periodic saves. Training completion and early stage transitions at the minimum learning rate still trigger a save. |
| `output_descriptor` | `0` | In prediction mode, append to `descriptor.out` with configuration averages (1) or atomic descriptors (2). |
