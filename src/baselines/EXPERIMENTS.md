# Paper experiment outline (draft 3)

Every experiment runs through the baseline pipeline (export, native trainer, shared evaluator, `metrics.json`, aggregator) on the task queue of `RUNBOOK_FULL.md`, with 5 seeds. Eq-FSA joins by adding one model name.

The pipeline for every experiment below is built and verified at pilot scale on the test box; production runs are on the cluster (`PLAN_WAVES.md` status table). Where a section disagrees with the latest decisions, the decisions win.

Rules fixed so far:
- No MD in the paper.
- Every number in the paper is produced by us. Literature is used only to choose protocols, datasets and baselines, never to quote results.
- The long-range baselines are run by us, and we must be able to recreate each one.
- No commercial licenses: COSMO-RS means openCOSMO-RS, not COSMOtherm.

Status words in the tables: **DONE** runs today, **BUILT** loader, export and registry entry exist and ran at pilot scale on the test box, **DROPPED** not run, **NOT REGISTERED** no experiment id. Items marked (unverified) were not confirmed against a primary source.

Latest decisions (override anything below that disagrees):
- The long-range sets are E2a-E2g. E2h phosphorene exfoliation is dropped unless the source data of the paper is supplied (its reference curve is not in the public data); OE62 (E2i) is dropped; the optional sets E2j are not registered. 4G-HDNNP stays as a baseline and runs on the E2e sets only.
- SN2 uses the full dataset: all 452,709 frames, all halogens (F, Cl, Br, I), fragments kept. We do not reproduce RSA's F/I subset or compare against RSA's published numbers: every comparison is our own benchmark of our models on our data, and every number in the paper comes from our runs.
- Gates G1-G7 are a diagnostic for our own code. They are never run inside a campaign or training job and never remove an experiment or a model; a miss against a reference is investigated (recipe, split or structures, units, unpublished hyperparameters, a reference that is hard to reproduce) and each reference carries a comparability class (`PLAN_WAVES.md` section 5).
- Gate G4 (RSA random charges and liquid NaCl, short range vs long range at equal receptive field) is qualitative: it passes on our own runs when the long-range model beats the short-range one on force MAE; RSA's published values are context only.
- Gate G7 threshold is 5% (proposed, from measured rerun noise: PaiNN on rMD17 aspirin energy MAE varies by 1.7% coefficient of variation between identical runs).
- SN2: 90/10 split with train and test kept dissimilar (design in `PLAN_WAVES.md` section 4); working set 20,000 frames, train 15,325 / validation 1,703 / test 1,997, 975 removed.
- Liquid NaCl: 80/10/10 split, 811 / 101 / 102 of the 1,014 configurations, the same ratios as water and random charges.
- Solvation (E4) is in scope: six solvation heads on FreeSolv, Solv@TUM and the combined set; the classical reference is FreeSolv's bundled GAFF column only, no alchemical runs; COSMO-RS and xtb are deferred until an ORCA 6 license is confirmed. MACE-OFF23 weights (ASL, non-commercial) are approved as an optional backbone for `solvation_mace`; the default starts fresh. Solv@TUM is CC-BY-SA-4.0.
- Charge: SpookyNet-style charge embedding for SchNet and PaiNN, plus a "no charge input" row.
- Add-ons (LES, RSA, Ewald message passing) run on MACE and PaiNN first; LODE and LOREM are standalone; 5 seeds everywhere.
- Eq-FSA is not in the queue until the requirements of `docs/eqfsa_requirements.md` are met.
- Gate references are verified in the papers: G2 MACE aspirin 2.2 meV and 6.6 meV/A, NequIP 2.3 meV and 8.2 meV/A; G5 Ko et al. Table 1 (DFT-optimized structures, apples to oranges) plus the Supplementary Information test RMSE per data set (partly comparable); G6 MoleculeNet FreeSolv GNN test RMSE 1.15 to 1.63 kcal/mol.
- The G6 band 0.6 to 2.0 kcal/mol is a proposal, and the 0.6 kcal/mol FreeSolv uncertainty is a default value in the reference file, not a measured floor.
- Gate tolerances (`docs/repro.md`): G1 15% with a 1 meV floor, G2 25%, G3 retrain 25% and G3 evaluation 1e-6 relative, G5 50%, G6 GNN band 0.6 to 2.0 kcal/mol, G6 GAFF 1e-9 relative, G7 5%; all proposals except G3 evaluation, G4 and G6 GAFF.
- The LES, LES-charges, RSA, PSWF-LR and EquiEwald papers do not state whether their dimer models train on total or binding energy, and the shipped cace-lr-fit notebooks train on `inter_energy`; our E2a trains on the total energy as our own protocol, with the binding-scale conversion for G3 (`repro/dimer_binding.py`).
- E1 runs all 12 models (six baselines plus LES, RSA and Ewald MP on MACE and PaiNN); the cutoff sweep E2k covers baselines only.
- Hyperparameters: the six baselines are tuned for E2; each sweep starts from the literature default (trial `sw000`), runs at most 8 trials (6 for the large E1 sets and EquiformerV2), and keeps the default unless a trial improves validation by more than `min_improvement` 0.02 (proposed) (`docs/hyperparameters.md`).
- Registry task counts: E1 1,200; E2a 420; E2b 80; E2c 70; E2d 70; E2e 320; E2f 1,120; E2g 70; E2k 480; E3 480 (deferred); E4 240; E5 0.
- Work plan, waves and gates: `PLAN_WAVES.md`.

## 1. Where the benchmarks come from (diversity check)

Papers surveyed: RSA (arXiv:2510.13055), LES (2408.15165), LES charges (2412.15455), PSWF-LR (2606.06617), EquiEwald (2603.18389), LES perspective (2512.18029). Sets used by two or more of them are the de facto standard; sets used by only RSA are marked.

| Set | Papers that use it | Standard? |
|---|---|---|
| Charged and polar dimers, train 5-12 A, test 12-15 A | RSA, LES, LES charges, PSWF-LR, EquiEwald (different monomers) | yes, 5 papers |
| Ko et al. charge-transfer set (C10H2/C10H3+, Ag3+/-, Na8/9Cl+, Au2-MgO) | LES charges, PSWF-LR, perspective | yes, 3 papers; the perspective notes it may not be hard enough |
| Random charges | RSA, LES charges, PSWF-LR | yes, 3 papers |
| Liquid NaCl (1014 configs) | RSA, LES | yes, 2 papers |
| Bulk water (64 molecules) | RSA, LES, perspective (RPBE-D3, a second dataset) | yes, 3 papers |
| SPICE polar dipeptides | LES charges, PSWF-LR | yes, 2 papers |
| SN2 reactions (PhysNet data) | RSA only | no |
| Phosphorene exfoliation | RSA only | no; dropped |
| OE62 | perspective mentions it via Ewald message passing; numbers not read | dropped |

The first six sets recur across independent groups; SN2 is RSA-specific and stays as our own benchmark. Phosphorene (E2h) and OE62 (E2i) are dropped.

## 2. Protocol rules for every experiment

1. Models: MACE, NequIP, Allegro, SchNet, PaiNN, EquiformerV2, plus the long-range baselines of section 5, then Eq-FSA. 5 seeds.
2. Metrics: energy and force MAE and RMSE (meV/atom, meV, meV/A).
3. Receptive-field control (RSA style): compare at equal total receptive field, cutoff times layers.
4. Tiny sets (10 dimer frames): seeds vary initialization only, since the split is fixed by the protocol.
5. Charge states: see section 6.

## 3. E1 Standard accuracy

rMD17 (10 molecules), MD22 (7), QM9 (energy only), ANI-1x (capped), SPICE (capped). All **DONE**; the MD22 (validation 5,000, test 20,000) and SPICE (200,000 / 5,000 / 20,000) caps are provisional (`config/caps.yaml`) and still open.

## 4. E2 Long-range benchmarks

| Id | System | Protocol | Reference level | Data location | Status |
|---|---|---|---|---|---|
| E2a | Dimer binding curves, one dimer per class CC, CP, PP, CA, PA, AA (LES and RSA use the first three) | periodic cubic box 30 A; train 10 frames at 5-12 A, test 3 frames at 12-15 A; energy (all-electron total, not `inter_energy`; the export keeps energyA, energyB and inter_energy as tags) and forces | HSE06 + many-body dispersion (LES) | `fit-lode/lode-datasets/{train,test}-id{0,2,3,4,5,6}.xyz` in github.com/BingqingCheng/cace-lr-fit (CC BY-NC 4.0, academic use allowed); origin is the BioFragment Database (Burns et al., JCP 2017); class order read from each frame's `label` field (`docs/data_locations.md`) | BUILT |
| E2b | SN2 reactions, F, Cl, Br and I ions | dissimilar 90/10 split of all frames (design in `PLAN_WAVES.md` section 4); generalization protocol on six-atom complexes and fragments | DSD-BLYP-D3(BJ)/def2-TZVP | Zenodo 10.5281/zenodo.2605341, `sn2_reactions.npz`, 119 MB, 452,709 structures, CC BY-4.0 | BUILT |
| E2c | Random charges, 128 atoms (64 at +1 e, 64 at -1 e), Coulomb plus repulsive LJ | generator after LODE (Grisafi and Ceriotti 2019); split not given in any paper read | exact classical | `fit-random-charge/random_charge.xyz` in cace-lr-fit (1,000 frames); `datasets/random_charges.py` holds the exact pair energy used in tests | BUILT |
| E2d | Liquid NaCl, 64 Na + 64 Cl, 1014 configs | 80/10/10 random split, 811 / 101 / 102 | not found | Zenodo 10.5281/zenodo.13985980, `ML_AB_NaCl_liquid` (VASP ML_AB, converted by `datasets/vasp_mlab.py`); Faller, Kaltak, Kresse, JCP 2024, doi 10.1063/5.0245615. The cace-lr-fit `NaCl.xyz` is the Na8/9Cl+ cluster set (E2e) | BUILT |
| E2e | Ko et al. set: C10H2/C10H3+, Ag3+/-, Na8/9Cl+, Au2 on MgO(001) | random 90/10 plus a validation set carved from train | not found | cace-lr-fit `fit-4hdnnp-*` (carbon chain, Ag cluster, NaCl cluster, Au2-MgO-Al); Ko et al., Nat. Commun. 2021, doi 10.1038/s41467-020-20427-2 | BUILT |
| E2f | Bulk water, 1593 configs of 64 molecules (RSA, LES) and RPBE-D3 water, 604 train / 50 test (perspective) | learning curves | revPBE0-D3 and RPBE-D3 | `fit-water/water.xyz` in cace-lr-fit (1,593 frames); RPBE-D3 set in LES-BEC (654 frames, seeded 50-frame test); Cheng et al., PNAS 2019 | BUILT |
| E2g | SPICE polar dipeptides: 12 dipeptides with one positive and one negative residue, 50 conformers each | test glu-arg, 10% of the rest as validation (cross-check against the cace-lr-fit split files: 495 / 55 / 50) | SPICE level | `SPICE.hdf5` on the cluster | BUILT |
| E2h | Phosphorene exfoliation curve | interlayer separation along [010], layers fixed | DFT + MBD | Zenodo 4003703 holds only the GAP-20 training database, no interlayer scan | DROPPED |
| E2i | Optional: OE62 | not read | not read | Stuke et al., Sci. Data 2020 | DROPPED |
| E2j | Optional: KF(aq) electrolytes, Cu-BTA, AIMD-Chig, buckyball catcher (already in MD22) | from LES charges, PSWF-LR, EquiEwald | various | not located | NOT REGISTERED |

Cutoff sweep E2k (**BUILT**): rerun E2c, E2d and both E2f waters with cutoff 3, 4.5, 6, 8 A for the six short-range baselines (add-ons have no receptive field to sweep), to show a bigger cutoff does not replace a long-range channel.

Dropped with MD: water RDF and dielectric response, interface slabs, runtime-in-MD benchmarks.

RSA code available for inspiration (github.com/rfhari/reciprocal_space_attention, MIT; read, not run):
- `mace/modules/rsa.py`, class `ReciprocalSpaceAttention(node_irreps, r_max, hidden=64, lebedev_M=6)`: one linear Q/K/V projection, rotation of Q and K by the phase of each k-vector (RoPE style), per-graph sum over atoms, learned scale `alpha`, LayerNorm and SiLU.
- k-vectors come from `EwaldPotentialTriclinic(auto_sigma=True, eps_real=1e-3, auto_cut=True, eps_k=1e-4, ...)` in `k_frequencies_triclinic.py` (not read), so the k-count is set by tolerances, not a flag.
- It is wired into every MACE interaction layer with a learned sigmoid gate that mixes the short-range and long-range node features.
- The repo is a full MACE fork with no requirements file, no datasets, no data loaders, no run instructions, and no RSA-specific tests.
- From reading the code (not running it): `MACE.forward` calls `self.efa[i](node_feats_x, data)` with the arguments in the wrong order, `hidden=None` is passed to a constructor that does `int(hidden)`, and `--enable_cueq` would raise a NameError; `ScaleShiftMACE` uses the correct call order.
- Our recreation is therefore a clean reimplementation, not a checkout.

## 5. Long-range baselines (we run these ourselves)

Survey result: pick four, plus RSA itself since the paper builds on it. "Best" is judged from how often the independent papers benchmark a method and what the perspective (2512.18029) says: LES and LOREM have some of the lowest errors on the Ko et al. sets, with the caveat that comparisons use different short-range backbones and are largely self-reported.

| Baseline | Mechanism | Code and license | Plug-in backbones | Our plan |
|---|---|---|---|---|
| LES (latent Ewald summation) | MLP gives each atom a latent scalar q; an Ewald sum of q gives the long-range energy; no charge labels | `ChengUCB/les` (CC BY-NC 4.0); MACELES lives in ACEsuit/mace main (MIT); NequIP-LES and an Allegro variant exist | MACE, NequIP, Allegro; SchNet and PaiNN not verified | decided: add-on on MACE and PaiNN (BUILT); SchNet only after the PaiNN version works |
| LOREM (metatrain) | long-range equivariant messages | metatrain, BSD-3, pip and conda; only its name and presence were verified, not the model details | its own architecture | standalone baseline via metatrain (BUILT) |
| LODE | Coulomb or 1/r^p potential fields by Ewald, expanded on local basis functions; no learned charges (Grisafi and Ceriotti, JCP 2019, doi 10.1063/1.5128375; Huguenin-Dumittan 2023 for the equivariant version) | featomic (the successor of rascaline, BSD-3) has a LODE spherical expansion; torch-pme (BSD-3) does the Ewald/PME part; no packaged LODE model found | descriptor-based, not message passing | descriptor plus head, standalone (BUILT; training uses a pure-PyTorch descriptor because featomic drops second derivatives) |
| Ewald message passing (Kosmala et al., ICML 2023) | learnable filters on the reciprocal-space structure factor of atom features, back-transformed to messages | arXiv ID, code and license not verified | PaiNN and eSCN used in the papers read | code at github.com/arthurkosmala/ewaldmp (Hippocratic License 3.0, nothing copied); implemented from the paper on PaiNN and MACE (BUILT) |
| RSA | linear-time attention in Fourier space, section 4 | MIT, buggy fork | MACE in the repo; claimed backbone-agnostic | clean reimplementation as an add-on module for MACE and PaiNN (BUILT) |
| 4G-HDNNP (Ko et al.) | charge equilibration with learned electronegativities, trained on reference partial charges | own implementation (BUILT) | none | kept; runs on the E2e sets only (needs per-atom reference charges) |
| Dropped: DPLR | Wannier centers, insulators only, needs Wannier labels | DeePMD-kit | DeePMD | not run |

Two ways to use an add-on: the add-on module on top of a backbone (LES, RSA, Ewald MP on MACE/PaiNN/SchNet) and standalone models (LODE, LOREM). Eq-FSA is compared against both. Add-ons go on MACE and PaiNN first.

## 6. Charged systems with SchNet and PaiNN (no native charge input)

What the literature does (verified):
- SpookyNet adds a total-charge embedding and a spin embedding to the initial atom features, x0 = e_Z + e_Q + e_S, and notes Ag3+ and Ag3- cannot be told apart without it. (The details of how the embedding is spread over atoms came from a summary.)
- 4G-HDNNP and CENT use charge equilibration, which conserves total charge.
- PolarMACE (a MACE-OMOL family model, MACE docs) takes charge and spin as `atoms.info` fields and enforces them with Fukui equilibration; MACE-OMOL-0 has a charge and spin embedding. Plain MACE has no charge input in its README.
- I could not read how RSA, LES and CACE gave their short-range baselines the charge state (not found), and SchNetPack, NequIP, Allegro and fairchem charge support is unverified.

Options for us, in order of preference:
1. Charge embedding added to the initial node features of SchNet and PaiNN (SpookyNet style), supplied as a per-frame field from the export. Needs a small patch to each backbone's input layer.
2. A global charge token: one extra pseudo-atom of a reserved species whose type encodes the charge, placed at the centroid with a cutoff that reaches all atoms. Works with unmodified library code but is my own proposal, untested, and it changes the receptive field.
3. Choose sets where composition fixes the charge (C10H2 vs C10H3+, the charged dimers), and give SchNet and PaiNN no charge input for Ag3+/-, reporting that as a limitation.
4. Charge equilibration layer as a long-range baseline (4G-HDNNP style).

Decided: option 1 for SchNet and PaiNN, plus a "no charge input" row so the effect of the embedding is visible. MACE 0.3.9 has no charge input; its add-on glue passes zeros.

## 7. E3 Generalization (optional)

Deferred (registry: 480 tasks, rendered only with `--allow-deferred`). Learning curves on rMD17 aspirin and MD22 Ac-Ala3-NHMe at 4 train sizes. 3BPA and acetylacetone are dropped from the plan since no long-range paper uses them.

## 8. E4 Solvation free energy

Data in the repo (`stage_1/experiments`): FreeSolv (642 molecules, experimental hydration free energies, v0.52, CC-BY-4.0), Solv@TUM (5674 pairs kept of 5952, 146 solvents), combined set (6316 pairs).

Split protocols in the literature (what I could verify, and what I could not):
- MoleculeNet: random 80/10/10 with RMSE as the metric, plus a scaffold split that is much harder; random is recommended for FreeSolv (verified in the MoleculeNet paper).
- A 2025 hydration free-energy GNN study (PMC12302205) evaluates random, out-of-distribution and unseen-scaffold splits, which supports reporting several. I did not read it in detail.
- For solute-solvent data (CombiSolv, Solv@TUM), Vermeire and Green use random, solute-extrapolation and solvent-extrapolation splits (my recollection; unverified, the paper was not read).
- FreeSolv has roughly 0.6 kcal/mol experimental uncertainty, so errors near that are noise-limited.

Proposed protocol:
| Dataset | Splits | Seeds |
|---|---|---|
| FreeSolv | random 80/10/10 (MoleculeNet), and scaffold 80/10/10 | 5; for the random split the seed changes the split and the init |
| Solv@TUM and combined | random pairs; solute-extrapolation (held-out solutes); solvent-extrapolation (held-out solvents, farthest-point sampling as planned) | 5 |

Methods we run ourselves:
| Group | Methods | Status |
|---|---|---|
| ML | six baselines plus long-range baselines plus Eq-FSA: pretrained backbone, pooled descriptor, readout MLP, fine-tuned on dG (the `SolvationBaseline` design) | BUILT: six solvation heads (`docs/solvation_heads.md`); registry E4 = 240 tasks |
| Classical, alchemical | GAFF2 and OpenFF with TIP3P water; FreeSolv's own calculated column (GAFF, AM1-BCC, TIP3P) is a free reference | alchemical runs are not planned (decided); the pass-through of FreeSolv's GAFF column is DONE |
| COSMO-RS | openCOSMO-RS 24a (Mueller et al., arXiv:2407.03434): open source, runs through ORCA 6.0, reports solvation free energy (its own paper reports about 0.45 kcal/mol average error on its own dataset, not FreeSolv). ORCA's license for cluster use not verified | deferred until an ORCA 6 license is confirmed |
| Implicit solvent, cheap | xtb GBSA, ALPB and CPCM-X (LGPL-3.0, conda-forge) | deferred with COSMO-RS |

Related comparisons found: ConSolv (arXiv:2606.24983, preprint) compares a solvent-conditioned ML potential with COSMO-RS on CombiSolv/Solv@TUM pairs and finds COSMO-RS the more accurate; CombiSolv-QM has about 10^6 COSMO-RS solvation free energies (11,029 solutes, 284 solvents); Moore, Cole, Csanyi (arXiv:2405.18171) benchmark GAFF, OpenFF and a MACE-based method on a 36-molecule FreeSolv subset. We do not quote their numbers.

## 9. Risks and gaps

1. Data: every registered E2 set has a confirmed location and checksum (`docs/data_locations.md`, `data/manifests/e2_longrange.json`). Phosphorene and OE62 are dropped.
2. Licenses: cace-lr-fit, LES and CACE are CC BY-NC 4.0 (academic use stated) and the LES algorithm has a provisional patent with "no restriction on academic use"; the RSA arXiv text is CC BY-NC-ND. We cite and recompute; we do not copy tables or figures.
3. HSE06, PBE0 and DFT+MBD references mean per-dataset reference energies must be fit.
4. Tiny training sets (10 frames) break the validation split the native trainers need; use a fixed carve-out and say so.
5. The contract stores lattice vectors as columns (ASE files store rows; the loaders transpose); the dimer boxes are 30 A.

## 10. E5 Cost and ablations

Inference time and memory vs atom count; parameters and time per epoch (already in `metrics.json`); Eq-FSA ablations (no long-range channel, no 1-hop cap, k-cutoff sweep, number of master nodes); composition-only linear baseline row. Deferred: the registry has no tasks for E5.

## 11. Build order

Steps 1-6 are built and verified on the test box (see the status table in `PLAN_WAVES.md`):
1. Registry of experiment ids, aggregator tables, `--only`-style selection of sets.
2. Charge field in export, evaluator and the SchNet and PaiNN input layers.
3. Loaders: E2g, E2c, E2a, E2b, E2d, E2e, E2f.
4. Long-range add-ons on MACE and PaiNN (LES, RSA, Ewald MP), then LODE, LOREM and 4G-HDNNP.
5. Solvation scalar-target heads; FreeSolv and Solv@TUM splits; GAFF column.
6. Cutoff sweep and learning curves (the cost benchmark E5 is deferred).

Remaining: the cluster work of `RUNBOOK_LONGRANGE.md` (images, gates, tuning, production).

## 12. Decisions

Decided:

| # | Question | Decision |
|---|---|---|
| 1 | Sets | E2a-E2g; E2h phosphorene dropped, OE62 (E2i) dropped, E2j not registered |
| 2 | Long-range baselines | add-ons on MACE and PaiNN first; LODE and LOREM standalone; 4G-HDNNP kept (E2e only); SchNet add-ons only after the PaiNN versions work |
| 3 | SN2 | all 452,709 frames, all halogens, fragments kept; dissimilar 90/10 split; no comparison to RSA's published numbers |
| 4 | Liquid NaCl split | 80/10/10, 811 / 101 / 102 |
| 5 | Solvation | FreeSolv's bundled GAFF column only; no alchemical runs; COSMO-RS and xtb deferred; E4 in scope |
| 6 | Charge handling | charge embedding for SchNet and PaiNN plus a "no charge input" row |
| 7 | Gates | diagnostic only, never inside a campaign, never drop an experiment or model; G4 qualitative; G7 threshold 5% |
| 8 | Licenses | MACE-OFF23 weights approved (ASL, non-commercial); Solv@TUM is CC-BY-SA-4.0 |
| 9 | Eq-FSA | not in the queue (`docs/eqfsa_requirements.md`) |
| 10 | Seeds and numbers | 5 seeds; every number in the paper comes from our own runs |
| 11 | Dataset files | located and checksummed; the cluster fetch commands are in `RUNBOOK_LONGRANGE.md` section 3 |

Still open:
1. Caps for MD22 and SPICE (provisional in `config/caps.yaml`); the cost of scoring the capped test sets is unmeasured.
2. Hyperparameters and epoch counts per family (set by the tuning phase of `RUNBOOK_LONGRANGE.md` section 8); the G1 "published recipe" is not coded.
3. Gate tolerances other than G3 eval, G4 and G6 GAFF are proposals (G1 15% with a 1 meV floor, G2 25%, G3 retrain 25%, G5 50%, G6 GNN band 0.6 to 2.0 kcal/mol, G7 5%); all gate references are now verified in the papers, so the gates compare instead of refusing.
4. Whether the ORCA 6 license exists (COSMO-RS and xtb stay deferred until then).
5. Licenses not yet verified: MD22, rMD17, the SPICE data record, fairchem, RSA paper text.
6. E3 and E5 are deferred (E3 is registered with 480 tasks, E5 has none).
7. E2h returns only if the paper's source data is supplied.
8. Real-cluster checks: Slurm requeue and walltime signal (simulated on the test box), images on the cluster, the digest bind in a real run.
