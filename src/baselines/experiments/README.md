# experiments

Maps each paper item to an experiment id; every id expands to models x datasets x seeds (5) x sweep points.

```
python -m baselines.experiments.run --list
```

```
python -m baselines.experiments.run E2c --dry-run
```

| Paper item | Id | Datasets | Models | Tasks |
|---|---|---|---|---|
| E1 standard accuracy | E1 | rMD17 (10), MD22 (7), QM9, ANI-1x, SPICE | 6 baselines + 6 add-ons | 1200 |
| E2a dimer binding curves | E2a | 6 dimer classes | 6 baselines + 6 add-ons | 360 |
| E2b SN2 reactions | E2b | SN2, dissimilar 90/10 | 12 + 2 no-charge rows | 70 |
| E2c random charges | E2c | random charges | 12 | 60 |
| E2d liquid NaCl | E2d | NaCl | 12 | 60 |
| E2e Ko et al. sets | E2e | C10, Ag3, NaCl clusters, Au-MgO | 12 + 2 no-charge rows on C10 and Ag3 (charge-varying; NaCl clusters are +1 in every frame, Au-MgO is neutral and periodic) | 260 |
| E2f bulk water | E2f | water, RPBE water x 8 train fractions | 12 | 960 |
| E2g SPICE dipeptides | E2g | glu-arg test | 12 | 60 |
| E2h phosphorene exfoliation | none | dropped | none | 0 |
| E2k cutoff sweep | E2k | E2c, E2d, both waters x 4 cutoffs | 6 baselines | 480 |
| E3 generalization (deferred) | E3 | rMD17 aspirin, MD22 Ac-Ala3-NHMe x 4 train fractions | 12 | 480 |
| E4 solvation free energy | E4 | FreeSolv (2 splits), Solv@TUM (3), combined (3) | 6 solvation heads | 240 |
| E5 cost and ablations (deferred) | E5 | spec only | none | 0 |

Priority order for the queue: E2 and E2k, then E4, then E1, then the deferred ids (the cut line is after E1).

E1 task ids are the campaign run names with the prefix `E1__` (`<model>_<dataset>_<split><cap suffix>_s<seed>`), so the registry list and `slurm/campaign.py` jobs match one to one and share exports; the registry adds the add-on models to the campaign's six baselines. E1 passes no `--charge` flag, like the campaign.

E2f uses LES's eight learning-curve fractions 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 0.9 (cace-lr-fit fig-2); E3 keeps its provisional 0.25 to 1.0.

The cutoff sweep E2k runs the six short-range baselines only. The add-ons are long-range modules on top of a short-range backbone; the sweep tests whether a larger receptive field replaces a long-range channel, which has no meaning for a model whose long-range channel is the object under test.
