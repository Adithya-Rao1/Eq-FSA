# Paper experiment outline (draft 3)

Every experiment runs through the baseline pipeline (export, native trainer, shared evaluator, `metrics.json`, aggregator) on the task queue of `RUNBOOK_FULL.md`, with 5 seeds. Eq-FSA joins by adding one model name. Nothing below is built yet; this file is for review.

Rules fixed so far:
- No MD in the paper.
- Every number in the paper is produced by us. Literature is used only to choose protocols, datasets and baselines, never to quote results.
- The long-range baselines are run by us, and we must be able to recreate each one.
- No commercial licenses: COSMO-RS means openCOSMO-RS, not COSMOtherm.

Status words: **DONE** runs today, **LOADER** needs a dataset loader and export, **CODE** needs new code, **LOCATE** the data file is not yet confirmed, **ASK** needs your decision (last section). Items marked (unverified) were not confirmed against a primary source and must be checked before use.

Latest decisions (override anything below that disagrees):
- The long-range sets are E2a-E2g (E2h phosphorene exfoliation is dropped: its reference curve is not in the public data); OE62 is dropped; 4G-HDNNP stays as a baseline.
- SN2 uses the full dataset (all 452,709 frames, all halogens, fragments kept). We do not reproduce RSA's F/I subset or compare against RSA's published numbers: every comparison is our own benchmark of our models on our data.
- Gate G4 (RSA random charges and liquid NaCl, short range vs long range at equal receptive field) passes on our own runs when the long-range model beats the short-range one on force MAE; RSA's published values are context only and do not set the pass magnitude.
- SN2: 90/10 split with train and test kept dissimilar (design in `PLAN_WAVES.md` section 4).
- Solvation: FreeSolv's bundled GAFF column only, no alchemical runs; COSMO-RS and xtb are deferred until an ORCA 6 license is confirmed.
- Charge: SpookyNet-style charge embedding for SchNet and PaiNN, plus a "no charge input" row.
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
| Phosphorene exfoliation | RSA only | no |
| OE62 | perspective mentions it via Ewald message passing; numbers not read | candidate, ASK 1 |

So six of the eight sets recur across independent groups; SN2 and phosphorene are RSA-specific. Keep them for the direct RSA comparison (you asked to recreate RSA), or swap one for OE62 (ASK 1).

## 2. Protocol rules for every experiment

1. Models: MACE, NequIP, Allegro, SchNet, PaiNN, EquiformerV2, plus the long-range baselines of section 5, then Eq-FSA. 5 seeds.
2. Metrics: energy and force MAE and RMSE (meV/atom, meV, meV/A).
3. Receptive-field control (RSA style): compare at equal total receptive field, cutoff times layers.
4. Tiny sets (10 dimer frames): seeds vary initialization only, since the split is fixed by the protocol.
5. Charge states: see section 6.

## 3. E1 Standard accuracy

rMD17 (10 molecules), MD22 (7), QM9 (energy only), ANI-1x (capped), SPICE (capped). All **DONE**; MD22 and SPICE caps are ASK 4.

## 4. E2 Long-range benchmarks

| Id | System | Protocol | Reference level | Data location | Status |
|---|---|---|---|---|---|
| E2a | Dimer binding curves, one dimer per class CC, CP, PP, CA, PA, AA (LES and RSA use the first three) | periodic cubic box 30 A; train 10 frames at 5-12 A, test 3 frames at 12-15 A; energy and forces | HSE06 + many-body dispersion (LES) | `fit-lode/lode-datasets/{train,test}-id{0,2,3,4,5,6}.xyz` in github.com/BingqingCheng/cace-lr-fit (CC BY-NC 4.0, academic use allowed); origin is the BioFragment Database (Burns et al., JCP 2017); no README in that folder, so the class order and provenance must be checked | LOADER |
| E2b | SN2 reactions, F, Cl, Br and I ions | 1-D binding curve along the reaction coordinate (RSA); we need a train/test rule | DSD-BLYP-D3(BJ)/def2-TZVP | Zenodo 10.5281/zenodo.2605341, `sn2_reactions.npz`, 119 MB, 452,709 structures, CC BY-4.0 | LOADER; subset rule ASK 5 |
| E2c | Random charges, 128 atoms (64 at +1 e, 64 at -1 e), Coulomb plus repulsive LJ | generator after LODE (Grisafi and Ceriotti 2019); split not given in any paper read | exact classical | none; RSA repo has no generator (not found) | CODE (generator) |
| E2d | Liquid NaCl, 64 Na + 64 Cl, 1014 configs | 80% train / 20% validation (RSA, LES) | not found | Faller, Kaltak, Kresse, JCP 2024, doi 10.1063/5.0245615; no download link found (the cace-lr-fit `NaCl.xyz` is in a `4hdnnp` folder, so it is probably the Na8/9Cl+ cluster, not this set; unverified) | LOCATE |
| E2e | Ko et al. set: C10H2/C10H3+, Ag3+/-, Na8/9Cl+, Au2 on MgO(001) | 90% train / 10% test | not found | Ko et al., Nat. Commun. 2021, doi 10.1038/s41467-020-20427-2 (page blocked for me); possibly in cace-lr-fit (`fit-4hdnnp-NaCl`, `fit-charged-dimer`; unverified) | LOCATE |
| E2f | Bulk water, 1593 configs of 64 molecules (RSA, LES) and RPBE-D3 water, 604 train / 50 test (perspective) | learning curves | revPBE0-D3 and RPBE-D3 | `fit-water/water.xyz` in cace-lr-fit (size and which dataset: unverified); Cheng et al., PNAS 2019 | LOCATE |
| E2g | SPICE polar dipeptides: 12 dipeptides with one positive and one negative residue, 50 conformers each | test glu-arg, 10% of the rest as validation (unverified, from a summary) | SPICE level | our SPICE export | LOADER |
| E2h | Phosphorene exfoliation curve | interlayer separation along [010], layers fixed | DFT + MBD | Deringer, Caro, Csanyi, Nat. Commun. 2020 (GAP-RSS data); link not found | LOCATE |
| E2i | Optional: OE62 | not read | not read | Stuke et al., Sci. Data 2020; page blocked for me | ASK 1 |
| E2j | Optional: KF(aq) electrolytes, Cu-BTA, AIMD-Chig, buckyball catcher (already in MD22) | from LES charges, PSWF-LR, EquiEwald | various | not located | ASK 3 |

Cutoff sweep E2k (**CODE**): rerun E2c, E2d, E2f with cutoff 3, 4.5, 6, 8 A for every baseline, to show a bigger cutoff does not replace a long-range channel.

Dropped with MD: water RDF and dielectric response, interface slabs, runtime-in-MD benchmarks.

RSA code available for inspiration (github.com/rfhari/reciprocal_space_attention, MIT; read, not run):
- `mace/modules/rsa.py`, class `ReciprocalSpaceAttention(node_irreps, r_max, hidden=64, lebedev_M=6)`: one linear Q/K/V projection, rotation of Q and K by the phase of each k-vector (RoPE style), per-graph sum over atoms, learned scale `alpha`, LayerNorm and SiLU.
- k-vectors come from `EwaldPotentialTriclinic(auto_sigma=True, eps_real=1e-3, auto_cut=True, eps_k=1e-4, ...)` in `k_frequencies_triclinic.py` (not read), so the k-count is set by tolerances, not a flag.
- It is wired into every MACE interaction layer with a learned sigmoid gate that mixes the short-range and long-range node features.
- The repo is a full MACE fork with no requirements file, no datasets, no data loaders, no run instructions, and no RSA-specific tests. From reading the code (not running it): `MACE.forward` calls `self.efa[i](node_feats_x, data)` with the arguments in the wrong order, `hidden=None` is passed to a constructor that does `int(hidden)`, and `--enable_cueq` would raise a NameError. `ScaleShiftMACE` uses the correct call order. Our recreation is therefore a clean reimplementation, not a checkout.

## 5. Long-range baselines (we run these ourselves)

Survey result: pick four, plus RSA itself since the paper builds on it. "Best" is judged from how often the independent papers benchmark a method and what the perspective (2512.18029) says: LES and LOREM have some of the lowest errors on the Ko et al. sets, with the caveat that comparisons use different short-range backbones and are largely self-reported.

| Baseline | Mechanism | Code and license | Plug-in backbones | Our plan |
|---|---|---|---|---|
| LES (latent Ewald summation) | MLP gives each atom a latent scalar q; an Ewald sum of q gives the long-range energy; no charge labels | `ChengUCB/les` (CC BY-NC 4.0); MACELES lives in ACEsuit/mace main (MIT); NequIP-LES and an Allegro variant exist | MACE, NequIP, Allegro; SchNet and PaiNN not verified | run on MACE and NequIP (native, no new library work), LES on PaiNN and SchNet is CODE |
| LOREM (metatrain) | long-range equivariant messages | metatrain, BSD-3, pip and conda; only its name and presence were verified, not the model details | its own architecture | run as a standalone baseline; details to read before coding |
| LODE | Coulomb or 1/r^p potential fields by Ewald, expanded on local basis functions; no learned charges (Grisafi and Ceriotti, JCP 2019, doi 10.1063/1.5128375; Huguenin-Dumittan 2023 for the equivariant version) | featomic (the successor of rascaline, BSD-3) has a LODE spherical expansion; torch-pme (BSD-3) does the Ewald/PME part; no packaged LODE model found | descriptor-based, not message passing | build descriptor + linear or MLP head with featomic, as in the original paper; CODE |
| Ewald message passing (Kosmala et al., ICML 2023) | learnable filters on the reciprocal-space structure factor of atom features, back-transformed to messages | arXiv ID, code and license not verified | PaiNN and eSCN used in the papers read | find the repo, then implement on SchNet and PaiNN; CODE |
| RSA | linear-time attention in Fourier space, section 4 | MIT, buggy fork | MACE in the repo; claimed backbone-agnostic | clean reimplementation as an add-on module for MACE, SchNet, PaiNN (CODE) |
| Optional: 4G-HDNNP (Ko et al.) | charge equilibration with learned electronegativities, trained on reference partial charges | not verified; HDNNP backbone only | none | drop unless you want it (ASK 2) |
| Dropped: DPLR | Wannier centers, insulators only, needs Wannier labels | DeePMD-kit | DeePMD | not run |

Two ways to use an add-on: the add-on module on top of a backbone (LES, RSA, Ewald MP on MACE/PaiNN/SchNet) and standalone models (LODE, LOREM). Eq-FSA is compared against both. Which backbones get add-ons is ASK 2.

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

Proposal: 1 for SchNet and PaiNN, MACE through its charge support if the pinned version has it (otherwise 1 as well), and report a "no charge input" row so the effect of the embedding is visible.

## 7. E3 Generalization (optional)

Learning curves on rMD17 aspirin and MD22 Ac-Ala3-NHMe at 4 train sizes. 3BPA and acetylacetone are dropped from the plan since no long-range paper uses them.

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
| ML | six baselines plus long-range baselines plus Eq-FSA: pretrained backbone, pooled descriptor, readout MLP, fine-tuned on dG (the `SolvationBaseline` design; today only MACE-OFF small, FieldSchNet and DeePMD are wrapped) | CODE: scalar-target wrappers for all models |
| Classical, alchemical | GAFF2 and OpenFF with TIP3P water; FreeSolv's own calculated column (GAFF, AM1-BCC, TIP3P) is a free reference | alchemical runs are a large new calculation; the pass-through is DONE; ASK 6 |
| COSMO-RS | openCOSMO-RS 24a (Mueller et al., arXiv:2407.03434): open source, runs through ORCA 6.0, reports solvation free energy (its own paper reports about 0.45 kcal/mol average error on its own dataset, not FreeSolv). ORCA's license for cluster use not verified | LOCATE; we run it ourselves on FreeSolv and Solv@TUM |
| Implicit solvent, cheap | xtb GBSA, ALPB and CPCM-X (LGPL-3.0, conda-forge) | run ourselves |

Related comparisons found: ConSolv (arXiv:2606.24983, preprint) compares a solvent-conditioned ML potential with COSMO-RS on CombiSolv/Solv@TUM pairs and finds COSMO-RS the more accurate; CombiSolv-QM has about 10^6 COSMO-RS solvation free energies (11,029 solutes, 284 solvents); Moore, Cole, Csanyi (arXiv:2405.18171) benchmark GAFF, OpenFF and a MACE-based method on a 36-molecule FreeSolv subset. We do not quote their numbers.

## 9. Risks and gaps

1. Data: only the dimers, water and SN2 have a confirmed location (cace-lr-fit and Zenodo). NaCl, the Ko et al. set, phosphorene and OE62 do not; the nature.com and pnas.org pages returned login or 403 errors to my fetcher.
2. Licenses: cace-lr-fit, LES and CACE are CC BY-NC 4.0 (academic use stated) and the LES algorithm has a provisional patent with "no restriction on academic use". The RSA arXiv text is CC BY-NC-ND. We cite and recompute; we do not copy tables or figures.
3. HSE06, PBE0 and DFT+MBD references mean per-dataset reference energies must be fit.
4. Tiny training sets (10 frames) break the validation split the native trainers need; use a fixed carve-out and say so.
5. Eq-FSA's k-space code uses the lattice-column convention fixed in the last commit; the dimer boxes are 30 A.

## 10. E5 Cost and ablations

Inference time and memory vs atom count; parameters and time per epoch (already in `metrics.json`); Eq-FSA ablations (no long-range channel, no 1-hop cap, k-cutoff sweep, number of master nodes); composition-only linear baseline row.

## 11. Build order (after you approve)

1. Registry of experiment ids, aggregator tables, `--exclude`-style selection of sets.
2. Charge field in export, evaluator and the SchNet and PaiNN input layers.
3. Loaders: E2g, E2c generator, E2a, E2b, then E2d, E2e, E2f, E2h as files are located.
4. Long-range add-ons: MACELES and NequIP-LES first (library support exists), then RSA, LES and Ewald MP on SchNet and PaiNN, then LODE and LOREM.
5. Solvation scalar-target wrappers; FreeSolv splits; GAFF2/OpenFF and openCOSMO-RS runs.
6. Cutoff sweep, learning curves, cost benchmark.

## 12. Decisions needed

1. Keep the eight sets as listed (six recurring, SN2 and phosphorene RSA-specific), or swap SN2 or phosphorene for OE62?
2. Long-range baselines: which backbones get the add-ons (my proposal: MACE and PaiNN for LES, RSA and Ewald MP; LODE and LOREM standalone)? Keep 4G-HDNNP?
3. Optional sets (E2j) in or out?
4. Caps for MD22 and SPICE.
5. SN2 has 452,709 structures; which subset and what train/test rule for the binding curve? (RSA gives none.)
6. Solvation: run alchemical GAFF2/OpenFF (large) or use FreeSolv's bundled GAFF column only? Is an academic ORCA 6 license available on the cluster for openCOSMO-RS?
7. Charge handling: go with option 1 (charge embedding) for SchNet and PaiNN?
8. Dataset files: can you or the collaborator download NaCl, the Ko et al. set, phosphorene and (if kept) OE62 from the cluster side? My fetcher is blocked on those publisher pages.
