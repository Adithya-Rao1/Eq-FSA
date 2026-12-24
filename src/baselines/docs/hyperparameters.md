# hyperparameters

Published training recipes for every model and data-set group of the benchmark, the defaults to use without tuning, and the sweep that `config/hparam_sweeps.yaml` defines for the cluster (no sweep trial has run yet). Every source id in backticks is an entry of `sources` in that yaml with its citation and locator; a row is `verified` only if the value was read in that source (papers and config files fetched 2026-12-23), otherwise `unverified`.

## Contradictions between sources and with the wrappers

| Parameter | Sources disagree | Our wrapper default |
|---|---|---|
| MACE force weight (energy weight 1) | 1000 `mace-2022`; 100 `mace-args`; 1000 then 10 in two stages `mace-off`; energy:force 1:10 with SWA `lorem-2025` | 100 |
| MACE size | 2 layers, 256 channels, lmax 3 on rMD17 `mace-2022`; 96 to 192 channels, max L 0 to 2 `mace-off`; 128 channels, max L 2 `lorem-2025` | 128 channels, max L 2, 2 interactions |
| MACE batch size | 5 `mace-2022`; 10 `mace-args`; 32 `lorem-2025` | 32 |
| NequIP loss | total-energy MSE 1 vs force MSE 1000 `nequip-2022`; per-atom MSE 1:1 `nequip-cfg` | per-atom MSE 1:1 |
| NequIP plateau scheduler | patience 50, factor 0.8 `nequip-2022`; patience 100, factor 0.5 `nequip-cfg` | not read in the wrapper |
| NequIP learning rate | 0.01 small molecules, 0.005 periodic `nequip-2022`; 0.005 (0.01 to 0.005 best) `nequip-cfg` | 0.005 |
| Allegro learning rate | 0.002 rMD17, 0.001 QM9 `allegro-2023`; 0.001, best 0.002 to 0.0005 `allegro-cfg` | 0.005 (shared with NequIP, above the documented range) |
| EquiformerV2 EMA and energy coefficient | EMA 0.999, energy 2, force 100 on OC20 `eqv2-2024`; the wrapper chose 0.99 and 20 after short rMD17 runs (its argparse help gives the measurements) | 0.99 and 20 |
| SchNet size and cutoff | T=6, F=64, no cutoff `schnet-2018`; F=128, 6 interactions, cutoff 5 `schnetpack-cfg` | schnetpack defaults, cutoff 5 |
| PaiNN learning rate and batch | QM9 5e-4 and 100, MD17 1e-3 and 10 `painn-2021` | 1e-3 and 10 for every set |
| LES self-energy | reference code and README subtract it by default `les-readme`; the paper formula has no subtraction `les-2024` | not subtracted |
| Ewald-MP k cutoff | 0.4 to 1.0 per 1/A, ablation to 1.6 `ewaldmp-2023`; our closed-form non-periodic integral replaces the paper's voxel grid, so the numbers are not directly comparable | 1.5 |

## Per-model recipes

Data-set groups: QM9 (U0 energy only), rMD17, MD22, ANI-1x subset, SPICE subset, E2 sets (dimers, SN2, random charges, NaCl, water, dipeptides, Ko sets), E4 (FreeSolv, Solv@TUM).

### SchNet

| Parameter | Value | Data set | Source | Status |
|---|---|---|---|---|
| optimizer | Adam | QM9, MD17 | `schnet-2018` | verified |
| batch size | 32 | QM9, MD17 | `schnet-2018` | verified |
| lr schedule | exponential decay by 0.96 every 100,000 steps | QM9, MD17 | `schnet-2018` | verified |
| initial lr | 1e-3 (MD17), 5e-4 (QM9) | schnetpack configs | `schnetpack-cfg` | verified |
| interactions, features | T=6, F=64 | QM9 | `schnet-2018` | verified |
| interactions, features | 6, 128 | schnetpack default | `schnetpack-cfg` | verified |
| cutoff | none, Gaussians to 20 A | QM9 | `schnet-2018` | verified |
| cutoff | 5.0 | schnetpack MD17 and QM9 | `schnetpack-cfg` | verified |
| energy weight in force training | 0.01 (force 0.99 in schnetpack) | MD17 | `schnet-2018`, `schnetpack-cfg` | verified |
| training length | up to 10 million steps; under 750 epochs at T=6, 110k examples | QM9 | `schnet-2018` | verified |
| validation | validation set for early stopping; 110k train, 10k validation | QM9 | `schnet-2018` | verified |
| seeds | 3 repetitions averaged | QM9 | `schnet-2018` | verified |
| any recipe on ANI-1x, SPICE, MD22, E2 | none read | those sets | none | unverified |

### PaiNN

| Parameter | Value | Data set | Source | Status |
|---|---|---|---|---|
| optimizer | Adam, weight decay 0.01 | all | `painn-2021` | verified |
| lr | 5e-4 | QM9 | `painn-2021` | verified |
| lr | 1e-3 | MD17 | `painn-2021` | verified |
| lr search | largest rate that does not diverge on the ladder 1e-4, 5e-4, 1e-3 | all | `painn-2021` | verified |
| batch size | 100 (QM9), 10 (MD17) | QM9, MD17 | `painn-2021` | verified |
| scheduler | halve the lr when the smoothed (0.9) validation loss plateaus; patience 5 and stopping patience 30 (QM9), 50 and 150 (MD17) | QM9, MD17 | `painn-2021` | verified |
| width, cutoff | F=128, cutoff 5.0 | QM9, MD17 | `painn-2021` | verified |
| layers | 3 interactions | schnetpack default | `schnetpack-cfg` | verified |
| split | 110k train, 10k validation; MD17 950 train, 50 validation | QM9, MD17 | `painn-2021` | verified |
| force weight | force-only and combined loss with force weight 0.95 were both trained | MD17 | `painn-2021` | verified |
| OE62 settings | lr 1e-4, batch 8, weight decay 0.01, plateau patience 10 factor 0.5, 200 epochs, force multiplier 100 on OC20 | OE62, OC20 | `ewaldmp-2023` | verified |
| epochs | not stated | all | none | unverified |

### NequIP

| Parameter | Value | Data set | Source | Status |
|---|---|---|---|---|
| lr, batch | 0.01, 5 | small molecules (MD-17) | `nequip-2022` | verified |
| lr, batch | 0.005, 1 | periodic systems | `nequip-2022` | verified |
| blocks, l, features, rc | 5, l=3, 64, 4.0 | MD-17 | `nequip-2022` | verified |
| loss | energy 1, force 1000 on total-energy MSE (1 to N^2 default) | MD-17 | `nequip-2022` | verified |
| scheduler | decay 0.8 after 50 epochs without validation-force improvement | all | `nequip-2022` | verified |
| EMA, optimizer | 0.99; Adam with AMSGrad, no weight decay | all | `nequip-2022` | verified |
| stopping | 7 days, 1,000,000 epochs, lr below 1e-6, or 1,000 epochs without validation improvement | all | `nequip-2022` | verified |
| split | 950 train, 50 validation | rMD17 | `nequip-2022` | verified |
| example config | r_max 4 ("important to scan"), 4 layers, l 2, 32 features, batch 5, lr 0.005, plateau patience 100 factor 0.5, per-atom MSE 1:1 | example | `nequip-cfg` | verified |
| QM9, MD22, ANI-1x, SPICE | none read | those sets | none | unverified |

### Allegro

| Parameter | Value | Data set | Source | Status |
|---|---|---|---|---|
| architecture | 3 layers, 128 features, lmax 3 | rMD17 | `allegro-2023` | verified |
| cutoff | 7.0 (9.0 naphthalene) | rMD17 | `allegro-2023` | verified |
| lr, batch | 0.002, 5 | rMD17 | `allegro-2023` | verified |
| loss | energy 1, force 1000 | rMD17 | `allegro-2023` | verified |
| scheduler, EMA | plateau patience 100 factor 0.8; EMA 0.99; Adam without AMSGrad or weight decay | rMD17 | `allegro-2023` | verified |
| QM9 | 3 layers lmax 2 or 1 layer lmax 3, 256 features, rc 10, lr 1e-3, batch 16, EMA 0.999, gradient clip 100, patience 25 | QM9 | `allegro-2023` | verified |
| example config | r_max 6, 2 layers, lr 0.001 (0.002 to 0.0005 best, "often the most important"), batch 5, plateau patience 50 factor 0.5 | example | `allegro-cfg` | verified |
| MD22, ANI-1x, SPICE | none read | those sets | none | unverified |

### MACE

| Parameter | Value | Data set | Source | Status |
|---|---|---|---|---|
| lr, batch | 0.01, 5 | rMD17 | `mace-2022` | verified |
| loss | energy 1, force 1000, AMSGrad | rMD17 | `mace-2022` | verified |
| scheduler, EMA, weight decay | plateau patience 50 factor 0.8; EMA 0.99; 5e-7 | rMD17 | `mace-2022` | verified |
| architecture | 2 layers, 256 channels, lmax 3, cutoff 5, 8 Bessel functions | rMD17 | `mace-2022` | verified |
| split | 950 train, 50 validation, reshuffled each epoch | rMD17 | `mace-2022` | verified |
| command-line defaults | lr 0.01, batch 10, EMA 0.99, weight decay 5e-7, force weight 100, plateau patience 50 factor 0.8, r_max 5, 2 interactions, 8 radial basis, clip 10 | all | `mace-args` | verified |
| epochs | about 200,000 gradient updates (max epochs x train size / batch); example 1500 epochs at batch 10 | all | `mace-docs` | verified |
| SWA stage | raise the energy weight for the last 25% of epochs | all | `mace-docs` | verified |
| SPICE (MACE-OFF) | lr 0.01, force 1000, energy 40, EMA; stage two energy 1000, force 10, lr 2.5e-4; cutoff 4.5 to 6, channels 96 to 192, max L 0 to 2 | SPICE | `mace-off` | verified |
| QM9, MD22, ANI-1x | none read | those sets | none | unverified |
| E2 sets, MACE as baseline | energy:force 1:10 with SWA, 128x0e+128x1o, lmax 2, batch 32, two layers, cutoff 5 | NaCl cluster, SN2, biodimers, MgO | `lorem-2025` | verified |
| random charges, NaCl | cutoff 5 with two layers (5 A, receptive field 10); cutoff 6 with one layer; other values not published | random charges, NaCl | `rsa-2025` | verified |

### EquiformerV2

| Parameter | Value | Data set | Source | Status |
|---|---|---|---|---|
| optimizer, schedule | AdamW, cosine with 0.1 epoch linear warmup | OC20 S2EF-2M | `eqv2-2024` | verified |
| lr, batch, epochs | 2e-4, 64, 12 (4e-4 for 20 or 30 epochs) | OC20 S2EF-2M | `eqv2-2024` | verified |
| regularization | weight decay 1e-3, dropout 0.1, stochastic depth 0.05, clip 100 | OC20 S2EF-2M | `eqv2-2024` | verified |
| EMA | 0.999 | OC20 | `eqv2-2024` | verified |
| loss | energy 2, force 100 | OC20 | `eqv2-2024` | verified |
| geometry | cutoff 12, 20 neighbors, 600 radial bases, Lmax 6, Mmax 2, 12 blocks | OC20 S2EF-2M | `eqv2-2024` | verified |
| any recipe on QM9, rMD17, MD22, ANI-1x, SPICE | none read | those sets | none | unverified |

### Add-ons on MACE and PaiNN

| Parameter | Value | Data set | Source | Status |
|---|---|---|---|---|
| LES sigma | 1 A (0.5 to 2 A reasonable; 1 A best on water); 1.5 A for dipeptides and Na8/9Cl+ | dimers, water, dipeptides | `les-2024`, `les-charges-2024` | verified |
| LES k cutoff | 2 pi/dl with dl 3 A (dimers, Na8/9Cl+), 2 A (water, Au2-MgO), 1 A (random charges) | various | `les-2024`, `les-charges-2024` | verified |
| LES self term | removed by default in the reference code | all | `les-readme` | verified |
| LES learning rate, batch, epochs | not stated | all | none | unverified |
| RSA | random charges sigma 5 A, cutoff 5 with two layers; NaCl cutoff 6 with one layer; loss L1 energy plus lambda times L1 force; k-vector count set by tolerances in the reference code | random charges, NaCl | `rsa-2025` | verified |
| RSA learning rate, batch, epochs, hidden width, k cutoff | not stated | all | none | unverified |
| Ewald-MP periodic and aperiodic | ck 0.4 (SchNet) to 0.6 (PaiNN), voxel 0.2, N_RBF 48 and 128 | OE62 | `ewaldmp-2023` | verified |
| Ewald-MP shells (our closed form) | none | all | none | unverified |

### LODE, LOREM, 4G-HDNNP

| Parameter | Value | Data set | Source | Status |
|---|---|---|---|---|
| LODE smearing and cutoff | 1.0 A with cutoff 2 to 3 A (random charges); 1.0 A with cutoff 3 A (dimers) | random charges, dimers | `lode-2019` | verified |
| LODE network recipe | none (kernel and linear models in the paper) | all | none | unverified |
| LOREM architecture | cutoff 5, lmax 6, lmax LR 2, 128 scalar features, 8 channels, 32 radial basis | all | `lorem-2025` | verified |
| LOREM training | lr 4e-4 (MgO), 1e-4 (biodimers, SN2), 1e-3 (cumulene, NaCl); batch 32 or 64; 500 to 8000 epochs; E/F weights 0.5/0.5 (1000/1.0 on MgO); linear decay to 1e-6 after 10 epochs | MgO, biodimers, cumulene, NaCl, SN2 | `lorem-2025` | verified |
| LOREM tuning effort | about ten experiments per model, best of two seeds | all | `lorem-2025` | verified |
| 4G-HDNNP network | two hidden layers of 15 tanh neurons, cutoff 8 to 10 bohr, 90/10 split | Ko et al. sets | `hdnnp4g-2021` | verified |
| 4G-HDNNP optimizer, epochs, weights | not stated in the paper | Ko et al. sets | none | unverified |

### Data-set groups without a model-specific recipe

| Group | What the literature gives | Source | Status |
|---|---|---|---|
| SPICE subset | AdamW, batch 128, lr 5e-4 halved on plateau, equal energy and force weights in kJ/mol units, 118 epochs (the dataset paper's own model, not ours) | `spice-2023` | verified |
| SN2 | AMSGrad lr 1e-3, batch 32, w_E 1, w_F 100 (a.u.), EMA 0.999, early stopping, rcut 10 A; LOREM: lr 1e-4, batch 32, 500 epochs | `physnet-2019`, `lorem-2025` | verified |
| MD22 | train sizes only (6k for Ac-Ala3-NHMe); no neural-network recipe read | none | unverified |
| ANI-1x subset | none read | none | unverified |
| FreeSolv, Solv@TUM | Chemprop defaults: 50 epochs, batch 64, lr 1e-4 to 1e-3 to 1e-4, 80/10/10 split | `chemprop-docs` | verified |
| FreeSolv and Solv@TUM heads on our backbones | none read (fine-tuning recipe, backbone learning-rate ratio) | none | unverified |

## Defaults to use without tuning

- Optimizer Adam or AMSGrad, EMA 0.99, reduce-on-plateau with factor 0.8 (`mace-2022`, `nequip-2022`, `allegro-2023`) and early stopping on the validation force error.
- Small batches for force training: 5 to 10 for rMD17 (`nequip-cfg`, `painn-2021`, `mace-2022`).
- Cutoff 5 A for molecules (`mace-2022`, `painn-2021`); compare equal receptive field, cutoff times layers, as the RSA benchmark does.
- Validation protocol: carve the validation set from training (rMD17 950/50 as in `nequip-2022`), select on validation error only.
- LES sigma 1 A and dl 2 A (`les-2024`); LOREM architecture of `lorem-2025`; 4G-HDNNP 15-15 tanh networks (`hdnnp4g-2021`).
- The same hyperparameters for every seed of a (model, group); five seeds on top.

## What to sweep, and why

| Parameter | Models | Reason |
|---|---|---|
| learning rate | all | Allegro's config calls it "often one of the most important hyperparameters to tune" (`allegro-cfg`); Allegro's wrapper default lies outside the documented range |
| batch size | all | NequIP found a small batch "an important hyperparameter" (`nequip-2022`); PaiNN reports larger batches converge to larger errors when forces are trained (`painn-2021`) |
| cutoff | all with a flag | "important to scan" (`nequip-cfg`); published values span 4 to 7 A |
| energy:force weight | all, not QM9 | SchNet's trade-off study (`schnet-2018`, Table V) and the MACE force weights 10 to 1000 (`mace-2022`, `mace-off`, `lorem-2025`) |
| width and angular order | MACE | 256 channels and lmax 3 (`mace-2022`) versus our 128 and 2; SchNet and PaiNN width is not a wrapper flag |
| EMA decay, energy coefficient | EquiformerV2 | the wrapper's values differ from the paper's (table above) |
| sigma, dl, remove-self, output scale | LES | sigma 0.5 to 2 A (`les-2024`), dl 1 to 3 A (`les-charges-2024`), self-term default differs (`les-readme`) |
| k cutoff, hidden width | RSA | no published value to anchor on |
| k cutoff, N_RBF, shells | Ewald-MP | `ewaldmp-2023` Tables 1 and 2 |
| smearing, cutoffs, radial counts | LODE | `lode-2019` |
| lr, batch, cutoff, features, LR degree, energy weight | LOREM | `lorem-2025` Table 3 and Appendix D |
| lr, r-cut, hidden sizes, force and charge weights | 4G-HDNNP | `hdnnp4g-2021` fixes only the network and cutoffs |
| lr, backbone lr multiplier, batch, head width, freeze | E4 heads | `chemprop-docs` is the only anchor |

Epochs are not swept: they are a budget decision. `config/hparam_sweeps.yaml` gives a trial budget per group, and the production epoch count follows from `mace-docs` (about 200,000 updates) or the early-stopping rules.

Not swept because no wrapper flag exists, and kept fixed on purpose (user decision 2026-12-23): SchNet and PaiNN width and depth, NequIP and Allegro layers and features, RSA gate initialization, the weight decay of any model. Also fixed: EquiformerV2 batch size and cutoff (the OC20 values 64 and 12 do not fit our molecules or memory).

## Sweep design

- Trial `sw000` is the literature default as explicit flags (value and source per axis in the yaml); where no literature value exists the wrapper default is used and the axis status is `wrapper_default`.
- Trial `sw001` is the wrapper default where it differs, so the report compares literature, wrapper and best.
- The other trials change one axis at a time (learning rate and loss-weight ratio times 0.5 and 2, batch half and double, cutoff, then the model's own axes), whole axes only, under a cap of 8 trials (6 for the large E1 sets and EquiformerV2), plus one combined step (learning rate and batch both doubled) where it fits.
- The six baselines are tuned on E1 and on every E2 group; add-ons, standalone models and E4 heads on their own groups.
- A literature value no flag can express (MACE lmax semantics, the papers' total-energy loss weights, EquiformerV2 batch 64 and cutoff 12) is noted in the yaml and replaced by the closest expressible value.
- Rule (`selection` block): keep trial 0 unless another trial beats its validation metric by more than `min_improvement` (relative 0.02, a proposal) or the measured seed noise (`seed_noise_relative`, not measured yet); ties keep trial 0.
- One decision per group applies to every instance of the group (`instances` in the yaml) and every seed; no-charge rows take their base model's decision, and an untuned add-on group takes its base model's (`inherit_from`).
- Metrics: validation force MAE, validation energy MAE for QM9, validation RMSE for E4.

## Sweep tooling

| Function | Location | Implements |
|---|---|---|
| `load_sweep` | `slurm/sweeps.py:14` | reads and validates `config/hparam_sweeps.yaml` |
| `validate` | `slurm/sweeps.py:51` | schema, statuses, sources, caps, instances, selection block |
| `effective` | `slurm/sweeps.py:97` | value and basis (literature or wrapper default) of an axis in a group |
| `axes_for` | `slurm/sweeps.py:104` | axes that apply to a group |
| `neighbors` | `slurm/sweeps.py:112` | one-at-a-time values around the trial-0 value |
| `cap` | `slurm/sweeps.py:120` | trial cap of a (model, group) |
| `trials_labeled` | `slurm/sweeps.py:125` | tags, flags and labels: literature, wrapper default, one-at-a-time axes, combined steps |
| `trials` | `slurm/sweeps.py:146` | the same without labels |
| `n_trials` | `slurm/sweeps.py:150` | number of trials of a (model, group) |
| `group_of` | `slurm/sweeps.py:154` | group an instance key belongs to |
| `budget` | `slurm/sweeps.py:158` | trials x epochs x minutes per epoch at the measured pilot timings, and the first proposal's hours on the same rows |
| `budget_text` | `slurm/sweeps.py:182` | budget table, lower bound, saving, missing timings |
| `render` | `slurm/sweeps.py:199` | trial list and budget table |

The commands (render, budget, campaign phase, selection) are in `slurm_sweep.md`.

## Budget

Arithmetic: trials of a (model, group) times epochs per trial times minutes per epoch, summed over the rows that have a measured timing in `slurm/estimate.py` (pilot numbers; add-on rows use its placeholder cost factors). Epochs per trial are unchanged from the first proposal: 8 (QM9), 150 (rMD17), 10 (MD22), 6 (ANI-1x, SPICE, SN2), 300 (dimers), 100 (random charges, NaCl, dipeptides, Ko), 50 (water), 1000 steps (E4).

| | First proposal | Now |
|---|---|---|
| trials per (model, group) | 16 baselines, 12 others | 5 to 8 including the literature default |
| trials in total | 1176 (baselines on E1 only) | 1086 (480 for the six baselines on E1 and the E2 groups) |
| GPU-hours of the 16 timed rows (92 trials) | 408 | 153 (saving 255) |
| rows without a timing | rMD17, NequIP, Allegro, EquiformerV2, all E2 groups, E4 | 137 rows, listed by the render |

153 GPU-hours is a lower bound: the 137 rows without a measured timing (every E2 group of every model, rMD17, NequIP, Allegro, EquiformerV2, the E4 heads) are not in it, and the E2 groups add 480 baseline trials to the first proposal's scope. Add measured minutes per epoch with `--timing MODEL:GROUP=MIN` as they come in; the 5-seed production runs are not part of this budget.

## Decisions taken (2026-12-23)

1. The trial budget above is accepted in principle; compute is limited, so the sweep stays a small neighborhood of the literature defaults.
2. Selection metric: validation force MAE (energy MAE for QM9, RMSE for E4).
3. All seeds and all instances of a group share the selected settings; tuning runs on the representative instance, seed 0.
4. The six baselines are tuned for E2 too, not only the add-ons and standalone models.
5. The campaign reads the sweep file (`--sweep-file` of `phase1b_tune`).
6. No new sweepable flags; width, depth, layers, features, weight decay and RSA gate initialization stay fixed.
7. The sweep is centered on the literature defaults; production uses the literature defaults unless a trial clearly beats them.

## Open items

1. `min_improvement` 0.02 is a proposal; measure the seed-to-seed noise of the metrics (a repeat of trial 0 or the production seeds) and set `seed_noise_relative`.
2. Timings for the 137 unmeasured rows; the E2 and rMD17 timings decide whether the caps (6 to 8) are affordable.
3. LODE, LOREM and 4G-HDNNP are tuned on the E2 groups they run in the registry (4G-HDNNP on the Ko sets only); the first proposal also listed rMD17 and SPICE for them, which E1 does not run.
4. Add-ons are tuned on rMD17, SPICE and the E2 groups; on QM9, MD22 and ANI-1x they take the settings of their base model.
5. Literature transfers that are ours: EquiformerV2 learning rate, EMA and energy coefficient (OC20 recipe), Ewald-MP PaiNN values (voxel-grid integral versus our closed form), MACE `--max-l` 3 for the paper's lmax.
