# Build plan for ParaDev: long-range and solvation baselines

Scope is `EXPERIMENTS.md` (experiments E1-E5, long-range baselines, charge handling, solvation). This file is the work plan: waves, agents, gates, briefs. Waves 0-5 are built and merged into `new/longrange`; what is left is the cluster work.

## Status

| Wave | What it built | State |
|---|---|---|
| 0 | model contract and Eq-FSA stub, docs lint and file-size test, provenance block, `repro/references.yaml` | merged; verified on the test box |
| 1 | E2 data loaders and exports, SN2 dissimilar split, random charges, Ewald and structure-factor kernels, charge embedding, FreeSolv and Solv@TUM splits with the GAFF column | merged; verified on the test box with the real files |
| 2 | LES, RSA and Ewald message-passing add-ons (MACE and PaiNN), solvation heads for six backbones | merged; verified on the test box |
| 3 | 4G-HDNNP, LODE, LOREM standalone models, Ko et al. exports | merged; verified on the test box (LOREM needs a CUDA 13 driver) |
| 4 | `--train-fraction`, experiment registry and CLI, protocol evaluators, E2 and E4 report tables, campaign and tuning support | merged; verified at pilot scale on the test box |
| 5 | gate runner (G1-G7), Eq-FSA conformance tests, `RUNBOOK_LONGRANGE.md`, campaign phases for E2 and E2k, export, protocol and report CLIs | merged; verified on the test box with fake Slurm; G3 blocked (no evaluator for the shipped CACE checkpoints) |
| 6 | docs and consistency pass, stored G7 baselines, six container images built, classical provenance, NaCl 80/10/10 split | in progress; images built on the test box only |
| 7 | collaborator on the cluster: images, safety tests, gates, tuning, 5-seed production | needs the cluster |

## 0. Start here (orchestrator briefing)

**Project.** Eq-FSA is an equivariant ML interatomic potential with a global (reciprocal-space) channel. Before it is finished, we build a reproducible benchmark of baselines so the identical experiments can be rerun with Eq-FSA.

The paper has no MD. This plan adds long-range and solvation baselines on top of the finished standard-benchmark baselines.

**Repo and branch.** `https://github.com/Adithya-Rao1/Eq-FSA`, work under `src/baselines/`, base branch `new/baselines`, integration branch `new/longrange`. Never push; commit only on your own worktree branch.

**Read in this order.**
1. `src/baselines/EXPERIMENTS.md`: experiment list E1-E5, long-range sets, baselines, charge handling, solvation. The "Latest decisions" block at the top overrides older text below it.
2. This file: waves, owned files, gates, brief template.
3. `src/baselines/RUNBOOK_FULL.md`: the existing task queue, workers and campaign flow that new experiments must plug into.
4. Repo-root `CLAUDE.md`: known bugs, server facts, working agreement.

**Existing code to reuse (do not rewrite).**
- `export/`, `trainers/*_wrapper.py`, `evaluation/`, `classical/`, `slurm/` (campaign, taskqueue, worker, refill, tuning, hparams), `report/aggregate.py`, `datasets/`.
- Solvation loaders and `SolvationBaseline` live in `src/stage_1/experiments/` (FreeSolv, Solv@TUM, combined sets); see `src/stage_1/experiments/CLAUDE.md`.
- RSA reference code: `https://github.com/rfhari/reciprocal_space_attention` (`mace/modules/rsa.py`). It has known bugs found by reading (argument order in `MACE.forward`, `hidden=None`, `--enable_cueq`), so reimplement rather than copy.
- Long-range data and checkpoints: `cace-lr-fit` (dimers, water, LES reproduction); SN2 on Zenodo `10.5281/zenodo.2605341`.

**What we are doing.** Build the model contract, the 7 long-range sets E2a-E2g, the Ewald/structure-factor kernels, charge handling for SchNet and PaiNN, the LES/RSA/Ewald-MP add-ons plus 4G-HDNNP, LODE and LOREM, the solvation heads and classical GAFF comparison, then the experiment registry, reproduction gates and docs. Everything runs on the cluster through the existing queue with 5 seeds.

**Hard rules.**
- Never train or sweep on the Mac; tiny CPU checks only, pilots on the test box. Give cluster commands to the user's collaborator via the runbook.
- Comments sparse (one line, only where non-obvious), American English, about 300 lines per file, vectorized tensor ops with a naive reference test.
- Do not quote literature numbers as results; run everything. Reference values are used only for gates and must be marked verified in `repro/references.yaml`.
- Report each result as PASS or FAIL with evidence. No attribution trailers on commits.

**Next action.** Finish Wave 6, then hand `RUNBOOK_LONGRANGE.md` to the collaborator (Wave 7).

## 1. Decisions that fix this plan

| Topic | Decision |
|---|---|
| Waves | waves 0-7 (7 is the collaborator), 2-5 agents each; one worktree and branch per agent from `new/baselines`; disjoint files within a wave; you approve between waves |
| Integration | an integration agent merges each wave into `new/longrange` after tests pass; you merge `new/longrange` into `new/baselines` |
| Reproduction | diagnostic gates for our own code, never inside a campaign and never removing an experiment or model; tolerance written down before the run (section 5) |
| Cluster gates | collaborator runs a numbered runbook section per gate and reports back |
| Docs | one short MD per module in `src/baselines/docs/`, with a table of public functions, file:line and the equation or paper section |
| Layout | new subpackages under `src/baselines`; about 300 lines per file; one concept per file |
| Reproducibility | one command per experiment id, checksummed data fetch, pinned images, fixed seeds, provenance block in `metrics.json` |
| Eq-FSA | model contract plus a stub that fails loudly; not in the queue until `docs/eqfsa_requirements.md` is met |
| Sets | E2a-E2g; E2h phosphorene dropped, OE62 dropped; 4G-HDNNP kept; all baselines run by us; 5 seeds; every number comes from our runs |
| Add-ons | LES, RSA, Ewald-MP on MACE and PaiNN first; LODE and LOREM standalone; SchNet add-ons only after the PaiNN versions work |
| SN2 | all 452,709 frames, all halogens, fragments kept; 90/10 split with train and test kept dissimilar (section 4); no comparison to RSA's published numbers |
| NaCl split | liquid NaCl 80/10/10: 811 / 101 / 102 |
| Solvation | E4 in scope; FreeSolv's bundled GAFF column only; no alchemical runs; COSMO-RS and xtb deferred until an ORCA 6 license is confirmed; MACE-OFF23 weights (ASL, non-commercial) approved; Solv@TUM is CC-BY-SA-4.0 |
| Charge | charge embedding for SchNet and PaiNN (option 1 in `EXPERIMENTS.md`), plus a "no charge input" row |

## 2. Target layout

```
src/baselines/
  contract/      Batch and model interface, registry, Eq-FSA stub
  longrange/     kernels/ (structure factors, k-vectors), addons/ (LES, RSA, Ewald MP, charge embedding), standalone/ (LODE, LOREM, 4G-HDNNP)
  datasets/      existing loaders, plus the new sets and split algorithms
  data/          fetch scripts and checksum manifests
  experiments/   registry, protocols, evaluators, run CLI
  repro/         references.yaml, checks, gate runner
  docs/          one MD per module
```

Rules for every file:
- Kernels are batched tensor operations: no Python loops over atoms, k-vectors or frames; each has a naive reference in the tests that it must match.
- Comments only for technical decisions, one line each; docstrings only where the name does not already say it. No history or provenance comments.
- Config in dataclasses or YAML, never magic numbers inside functions.
- American English everywhere.

## 3. Model contract (wave 0 deliverable)

Input batch: positions `(N,3)`, atomic numbers `(N,)`, graph index `(N,)`, cell `(B,3,3)` with lattice vectors as columns, periodic flags `(B,3)`, total charge `(B,)`. Output: energy `(B,)`, forces `(N,3)` from autograd. Every baseline, add-on, standalone model and Eq-FSA registers under a name and passes the same conformance test (shapes, dtype, force = minus energy gradient, rotation, translation, permutation, lattice-shift invariance).

## 4. SN2 dissimilar 90/10 split (design for wave 1)

Goal: test generalization, not interpolation. Proposal:
1. Subsample to a working set (20,000 frames, `SplitConfig.n_working`).
2. Describe each structure by sorted inter-atomic distances (permutation-invariant for the same composition) or by a SOAP-like descriptor, one fixed choice.
3. Pick the 10% test set by farthest-point sampling in descriptor space.
4. Remove from train any structure closer to a test structure than a threshold set by a quantile of the test-to-train distance distribution, and report how many were removed.
5. Test: the min train-to-test distance exceeds the median nearest-neighbor distance inside train; the split is deterministic given the seed; counts are reported. Result on the real file: train 15,325 / validation 1,703 / test 1,997, 975 removed, 432,709 unused, 39 composition groups.

## 5. Sanity checks

Local, CPU, seconds (tiny synthetic tensors only, per CLAUDE.md):

| Id | Check |
|---|---|
| L1 | rotation, translation, permutation and lattice-vector-shift invariance of every energy |
| L2 | force equals minus the finite-difference energy gradient |
| L3 | Ewald energy of an NaCl crystal reproduces the Madelung constant 1.7476; two point charges reproduce 1/r; result independent of the splitting parameter |
| L4 | reciprocal energy converges monotonically in the k-cutoff; triclinic cell gives the same result as the same crystal in a rotated orthorhombic cell |
| L5 | add-on with its gate off equals the base model bit for bit |
| L6 | a short-range model has zero dimer force beyond its receptive field; the add-on does not |
| L7 | charge embedding: Ag3+ and Ag3- give different outputs, same charge gives identical outputs, charge 0 equals no embedding |
| L8 | splits: counts, no overlap, SN2 dissimilarity guarantee, determinism |
| L9 | loader checksums and shapes on a tiny fixture of each format |
| L10 | tiny overfit: loss on 8 frames falls on CPU in seconds, for each model family |
| L11 | vectorized kernel equals its naive loop reference |
| L12 | docs lint: every public function appears in its module doc; no file above the size limit |

Reproduction gates G1-G7 (run by the `baselines.repro.gate` module; collaborator on the cluster). A gate checks that our pipeline reproduces a reference; it is a diagnostic for our own code, is never run inside a campaign or training job, and never removes an experiment or a model.
- Reference values are in `repro/references.yaml` with a verified flag; an unverified reference is reported, not blocking.
- Tolerances are in `repro/checks/tolerances.py` (proposed unless marked plan default).

| Id | Reproduce | Reference | Pass rule and default tolerance |
|---|---|---|---|
| G1 | SchNet and PaiNN on QM9 U0 | original papers | within 15% (1 meV floor), proposed |
| G2 | MACE and NequIP on rMD17 aspirin | original papers (all verified) | within 25%, proposed |
| G3 | LES on the cace-lr-fit fits: evaluate the shipped checkpoint, then retrain | shipped scripts and checkpoints | evaluation equal to 1e-6 relative (plan default, FAIL on a miss); retrain within 25%, proposed; blocked until an evaluator for the shipped checkpoints exists |
| G4 | RSA random charges and liquid NaCl, short range vs long range at equal receptive field | RSA Table 1, context only | qualitative: the long-range model beats the short-range one on force MAE |
| G5 | 4G-HDNNP on the Ko et al. sets | Ko et al. Table 1 (verified; DFT-optimized structures) and Supplementary Information test RMSE per data set (verified) | within 50%, proposed |
| G6 | FreeSolv: bundled GAFF MAE and RMSE recomputed from the file; one standard GNN on the random split | file; MoleculeNet protocol | GAFF recomputed to 1e-9 relative (plan default, FAIL on a miss); GNN RMSE in the band 0.6 to 2.0 kcal/mol, proposed |
| G7 | six baselines on QM9 and rMD17 aspirin, rerun after a refactor | `repro/g7_baselines/` (5-epoch seed-0 runs) | no test MAE more than 5% above the baseline (proposed from measured rerun noise); a miss is FAIL |

Verdicts:
- PASS (exit 0).
- FAIL (exit 1): an integrity check broke, e.g. the evaluator disagrees with itself or a refactor regressed.
- DEVIATES (exit 4): a miss against a reference.
- REFUSED (exit 3): unusable input or an unverified reference; exit 2 is a usage error.
- A miss is investigated, not acted on automatically: the report lists possible reasons (recipe, split or structures, units, unpublished hyperparameters, a reference that is hard to reproduce) and a comparability class of the reference.
- A clearly apples-to-oranges comparison (4G-HDNNP on a random test split against the paper's DFT-optimized structures) is not a failure: the experiment runs as our own, stated as applied to this domain.
- A FAIL stops that model and data-set pair until the report has been read; it is never a reason to drop it.

## 6. Waves

**Owns** = files the agent may create or edit (no overlap inside a wave). **PASS when** = the evidence the reviewer checks.

### Wave 0: contract and references (2 agents)

| Agent | Owns | PASS when |
|---|---|---|
| W0-A contract | `contract/`, `docs/contract.md`, docs-lint and file-size tests (L12), provenance writer in `evaluation/run_eval.py` | contract and conformance test pass on a toy model; Eq-FSA stub raises a clear error; provenance block (git SHA, image digest, data checksum, config) appears in `metrics.json` |
| W0-B references | `repro/references.yaml`, `docs/repro.md` | each G1-G6 entry has value, unit, source and a verified flag; unverified items listed for you or the collaborator to check against the PDF |

### Wave 1: data, kernels, charge (5 agents)

| Agent | Owns | PASS when |
|---|---|---|
| W1-A dimers, water, dipeptides | `datasets/{dimers,water,spice_dipeptides}.py`, `data/manifests/` for these | L9; loaders return the contract batch with total charge; tests on fixtures |
| W1-B SN2 and random charges | `datasets/{sn2,random_charges}.py`, `datasets/splits/dissimilar.py` | L8; generator reproduces a hand-checked 2-charge energy; SN2 split guarantee holds on a fixture (and on the real file at the cluster gate) |
| W1-C long-range kernels | `longrange/kernels/` | L3, L4, L11 |
| W1-D charge handling | `longrange/addons/charge_embed.py`, charge field in `export/` and `evaluation/` | L7; export round trip keeps the field |
| W1-E solvation data | `datasets/{freesolv_splits,solvtum_splits}.py`, GAFF-column evaluator | L8; GAFF MAE and RMSE equal an independent hand calculation on a fixture |

Cluster step after wave 1: fetch the real data by the scripts of `RUNBOOK_LONGRANGE.md` section 3 and run L8 and L9 on the real files.

### Wave 2: add-ons (3 agents)

| Agent | Owns | PASS when |
|---|---|---|
| W2-A LES | `longrange/addons/les.py`, MACELES and NequIP-LES glue files named `trainers/*_les.py` | L1, L2, L5, L6, L10 |
| W2-B RSA | `longrange/addons/rsa.py` (clean reimplementation, vectorized, fixes the repo bugs listed in `EXPERIMENTS.md`) | L1, L2, L5, L6, L11 |
| W2-C Ewald message passing | `longrange/addons/ewald_mp.py` (first locate and verify the original code and license, then implement for SchNet and PaiNN) | same checks; citation verified in the doc |

Cluster gates after wave 2: G3 (LES) and G4 (RSA), plus G1 and G2 reruns for the six baselines.

### Wave 3: standalone baselines and solvation models (4 agents)

| Agent | Owns | PASS when |
|---|---|---|
| W3-A 4G-HDNNP | `longrange/standalone/hdnnp4g.py` (first find a maintained implementation and its license) | L1, L2, L7; G5 spec written |
| W3-B LODE | `longrange/standalone/lode.py` (featomic descriptor plus linear or MLP head, torch-pme for the Ewald part) | L1, L2, L3, L10 |
| W3-C LOREM | `longrange/standalone/lorem.py` via metatrain (read the model details first) | same |
| W3-D solvation heads | `trainers/solvation_*.py` scalar-target wrappers for all models | tiny overfit on a fixture of 8 molecules for each model |

Cluster gates after wave 3: G5 and G6.

### Wave 4: experiments layer (4 agents)

| Agent | Owns | PASS when |
|---|---|---|
| W4-A registry and CLI | `experiments/registry.py`, `experiments/run.py`, README table from paper item to experiment id | `run <id> --dry-run` prints the full task list for every id; the queue campaign accepts the ids |
| W4-B evaluators | `experiments/protocols/`: binding curves, SN2 generalization, dipeptide test, learning curves, cutoff sweep | each protocol runs on a fixture and writes its JSON next to `metrics.json` |
| W4-C aggregation | `report/` additions for E2 and E4 tables and figures | tests on synthetic files; tables include seeds and missing runs |
| W4-D campaign and tuning | `slurm/` additions: resources, hyperparameter grids per family, estimate entries, `check_outputs` rules | existing slurm tests still pass; new ids render and submit-script tests pass |

### Wave 5: reproduction harness (3 agents)

| Agent | Owns | PASS when |
|---|---|---|
| W5-A gate runner | `repro/gate.py`, `repro/checks/` | compares a `metrics.json` with a reference entry and writes a PASS/FAIL report; refuses unverified references |
| W5-B Eq-FSA conformance | tests against the contract using the stub and the current `stage_1` model | stub fails loudly; the current model passes or the gap is listed |
| W5-C cluster runbook | `RUNBOOK_LONGRANGE.md` in the format of `RUNBOOK_FULL.md`, one section per gate | every command has expected output; reviewed against the code |

### Wave 6: docs and review (3 agents)

| Agent | Owns | PASS when |
|---|---|---|
| W6-A docs | `docs/*.md`, top-level README table | L12 passes; every public function listed with file:line and equation or section |
| W6-B style review | read-only; reports | no redundant comment, no file over the limit, no Python loop in a kernel, American English |
| W6-C end-to-end smoke | `tests/test_e2e_smoke.py` | every experiment id runs a tiny synthetic version on CPU in under a minute |

### Wave 7: cluster production (collaborator, no agents)

1. Run gates G1-G7 in order; read each report (a FAIL stops its pair until read, a DEVIATES is investigated).
2. Tuning on the representative instances (`config/hparam_sweeps.yaml`), then `estimate`.
3. Production runs through the queue, 5 seeds, in the order of the runbook.
4. Aggregate and archive a results tarball with provenance.

## 7. Agent brief template (paste into each ParaDev agent)

```
Task: <one sentence from the wave table>
Worktree: branch wave<N>-<agent> from new/baselines. Edit only the files listed under Owns.
Read first: src/baselines/EXPERIMENTS.md, PLAN_WAVES.md sections 2, 3, 5, and the docs of any module you touch.
Rules:
- Comments: file header 1-2 sentences; inline a phrase only where a line is truly non-obvious; no history or provenance comments; no explaining loops or basics. Load-bearing notes go in src/baselines/CLAUDE.md, not in code.
- American English. Match the surrounding style.
- Kernels vectorized (no Python loops over atoms, k-vectors or frames) with a naive reference test.
- Never run training or sweeps. Tiny synthetic CPU checks only. Cluster steps go into the runbook, not executed.
- Commit only to your own worktree branch, never push, never edit CLAUDE.md files unless the brief says so.
- Add or update docs/<module>.md: 1-3 sentences plus a table of public functions with file:line and the equation or section implemented.
Done when: <PASS when column>. Report PASS or FAIL per check with the command and its output.
```

## 8. Open items

- A. Caps for MD22 and SPICE (provisional in `config/caps.yaml`).
- B. Epoch counts and hyperparameters per family (set by the tuning phase); the G1 published recipe is not coded.
- C. Gate tolerances marked proposed in section 5; the G6 GNN band is a proposal (MoleculeNet Table 8 read: GNN test RMSE 1.15 to 1.63 kcal/mol).
- D. Whether the ORCA 6 license exists (COSMO-RS and xtb stay deferred).
- E. Licenses not yet verified: MD22, rMD17, the SPICE data record, fairchem, RSA paper text.
- F. G3 needs an evaluator for the shipped CACE checkpoints.
G. Real-cluster checks: Slurm requeue and walltime signal, images, digest bind.
H. E3 and E5 are deferred.
