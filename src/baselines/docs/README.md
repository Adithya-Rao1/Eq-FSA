# docs

One short document per module of `src/baselines`, each with a table of public functions and `file:line` locations. `tests/test_docs_and_size.py` checks the locations.

## Read in this order

Start with the plan and the commands, then the modules in the order the pipeline uses them.

1. `../EXPERIMENTS.md`: experiment list, long-range baselines, decisions (the "Latest decisions" block wins).
2. `../PLAN_WAVES.md`: status table, waves, gates.
3. `../RUNBOOK_FULL.md`: the task queue, workers and baseline campaign on the cluster.
4. `../RUNBOOK_LONGRANGE.md`: the cluster steps for the long-range and solvation work (the collaborator's checklist).
5. `contract.md`: the model interface every model implements.
6. `data_locations.md`: where each E2 file lives and how to fetch it.
7. `datasets_a.md`, `datasets_b.md`, `datasets_e.md`: loaders and splits (E2 sets, SN2 and random charges, E4).
8. `export_cell.md`, `export_longrange_cli.md`: extended-XYZ export with cell, pbc and charge, and its command line.
9. `longrange_kernels.md`, `charge_embed.md`: shared Ewald and k-vector kernels, charge embedding.
10. `les.md`, `rsa.md`, `ewald_mp.md`: the add-ons.
11. `standalone.md`, `hdnnp4g.md`, `lode.md`, `lorem.md`: standalone long-range models.
12. `solvation_heads.md`: E4 scalar-target heads.
13. `experiments.md`: experiment registry, run CLI and evaluation protocols.
14. `slurm_addons.md`, `slurm_e2_phases.md`: campaign support for add-ons, E4 and the E2 phases.
15. `hyperparameters.md`, `slurm_sweep.md`: literature recipes and the tuning sweep.
16. `repro.md`: reference values, gates G1-G7, tolerances, stored G7 baselines.
17. `report.md`: result tables and figures.
18. `images.md`: container images, versions, digests, licenses.
19. `eqfsa_requirements.md`, `eqfsa_conformance.md`: what the Eq-FSA model needs to join, and how far it is.
20. `library_notes.md`: behavior of third-party libraries behind the trainers and classical baselines.

## Per-document index

| Document | Contents |
|---|---|
| `contract.md` | `Batch`, `ModelOutput`, registry, conformance test |
| `data_locations.md` | verdicts, sources, checksums and fetch commands for E2 data |
| `datasets_a.md` | dimers, NaCl, water, SPICE dipeptide loaders |
| `datasets_b.md` | SN2, random charges, dissimilar split |
| `datasets_e.md` | FreeSolv and Solv@TUM splits, GAFF column |
| `export_cell.md` | exporters for E2 sets and Ko et al. sets |
| `export_longrange_cli.md` | `export.longrange_cli` |
| `longrange_kernels.md` | k-vector grids and structure factors |
| `charge_embed.md` | total-charge embedding for SchNet and PaiNN |
| `les.md`, `rsa.md`, `ewald_mp.md` | add-on modules and glue |
| `standalone.md` | function index of `longrange/standalone/` |
| `hdnnp4g.md`, `lode.md`, `lorem.md` | standalone models |
| `solvation_heads.md` | solvation heads for six backbones |
| `experiments.md` | registry, `run` CLI, protocols |
| `slurm_addons.md`, `slurm_e2_phases.md` | campaign phases and checks |
| `hyperparameters.md`, `slurm_sweep.md` | recipes, sweep, budget |
| `repro.md` | references, gates, tolerances |
| `report.md` | aggregation and figures |
| `images.md` | the six `mlip-*` images |
| `eqfsa_requirements.md`, `eqfsa_conformance.md` | Eq-FSA integration |
