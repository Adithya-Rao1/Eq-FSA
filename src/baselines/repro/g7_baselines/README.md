# G7 baselines

Twelve stored `metrics.json` files (six models on QM9 and on rMD17 aspirin) from a 5-epoch seed-0 smoke run of the real campaign pipeline; `manifest.json` records the commit, environments, commands and checksums.
They are regression references for `python -m baselines.repro.gate G7 --baseline-metrics`, not accuracy results: several models are far from converged after 5 epochs.
