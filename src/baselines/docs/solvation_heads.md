# solvation_heads

Scalar-target heads that fine-tune each baseline on solvation free energy dG (kcal/mol): backbone per-atom invariant features, pooled for solute and solvent, then a LayerNorm + MLP readout. Splits and the GAFF-column reference come from `datasets/freesolv_splits.py`, `datasets/solvtum_splits.py` and `evaluation/gaff_column.py`; no pretrained weights exist for NequIP, Allegro, SchNet, PaiNN and EquiformerV2 on this task, so those start fresh (MACE can load MACE-OFF23).

| Function | Location | Implements |
|---|---|---|
| `AtomBatch.to` | `trainers/solvation_head.py:52` | flat atoms of several molecules: z, pos, graph index |
| `collate_atoms` | `trainers/solvation_head.py:65` | concatenate molecules into one AtomBatch |
| `collate_examples` | `trainers/solvation_head.py:70` | solute batch, solvent batch and dG targets of a list of examples |
| `radius_edges` | `trainers/solvation_head.py:76` | directed pairs within r_max inside each graph |
| `pool_atoms` | `trainers/solvation_head.py:83` | mean, sum or both per molecule |
| `SolvationHead.set_target_stats` | `trainers/solvation_head.py:104` | output = mean + std * readout, with train-set dG mean and std |
| `SolvationHead.describe` | `trainers/solvation_head.py:108` | pooled invariant descriptor of one molecule set |
| `SolvationHead.forward` | `trainers/solvation_head.py:111` | readout of [solute descriptor, solvent descriptor] |
| `scalar_loss` | `trainers/solvation_head.py:116` | MSE or Huber on dG |
| `regression_metrics` | `trainers/solvation_head.py:124` | MAE and RMSE in kcal/mol and meV |
| `epoch_order` | `trainers/solvation_head.py:133` | permutation determined by (seed, epoch), so a resumed run sees the same batches |
| `Trainer.ckpt_path` | `trainers/solvation_head.py:152` | run_dir/solvation_ckpt.pt |
| `Trainer.save` | `trainers/solvation_head.py:155` | atomic write of step, model and optimizer state |
| `Trainer.resume` | `trainers/solvation_head.py:161` | restores step, model and optimizer from the checkpoint |
| `Trainer.batch_at` | `trainers/solvation_head.py:170` | training batch for a global step |
| `Trainer.fit` | `trainers/solvation_head.py:175` | step loop with gradient clipping and periodic checkpoints |
| `Trainer.predict` | `trainers/solvation_head.py:199` | dG predictions in eval mode |
| `Trainer.evaluate` | `trainers/solvation_head.py:207` | metrics of predictions against targets |
| `embed_conformer` | `trainers/solvation_head.py:211` | RDKit ETKDG conformer with MMFF relaxation |
| `build_examples` | `trainers/solvation_head.py:224` | examples from solute SMILES, solvent SMILES and dG |
| `load_dataset` | `trainers/solvation_head.py:231` | freesolv, solvtum or combined records with the W1-E splits |
| `base_parser` | `trainers/solvation_head.py:243` | shared CLI arguments |
| `dataset_checksum` | `trainers/solvation_head.py:265` | sha256 of SMILES, targets and split indices, the provenance `data_checksum` |
| `run_experiment` | `trainers/solvation_head.py:270` | train, evaluate val and test, add the GAFF column for FreeSolv, add the provenance block, write metrics.json |
| `cli_main` | `trainers/solvation_head.py:294` | entry point shared by all model files |
| `build_fresh_mace` | `trainers/solvation_mace.py:20` | randomly initialized MACE with the MACE-OFF element set |
| `load_mace` | `trainers/solvation_mace.py:35` | MACE-OFF23 .model file or a fresh backbone |
| `MaceExtractor.forward` | `trainers/solvation_mace.py:54` | invariant node features of every interaction layer |
| `add_args` | `trainers/solvation_mace.py:73` | `--mace-model` |
| `build_extractor` | `trainers/solvation_mace.py:77` | extractor from CLI arguments |
| `main` | `trainers/solvation_mace.py:81` | MACE solvation CLI |
| `build_representation` | `trainers/solvation_schnet.py:25` | SchNet representation |
| `load_representation` | `trainers/solvation_schnet.py:32` | fresh representation or the one of a trained SchNetPack model |
| `SpkExtractor.forward` | `trainers/solvation_schnet.py:46` | `scalar_representation` of a SchNetPack representation |
| `add_args` | `trainers/solvation_schnet.py:52` | `--backbone-model`, `--cutoff` |
| `build_extractor` | `trainers/solvation_schnet.py:57` | extractor from CLI arguments |
| `main` | `trainers/solvation_schnet.py:62` | SchNet solvation CLI |
| `build_representation` | `trainers/solvation_painn.py:16` | PaiNN representation |
| `add_args` | `trainers/solvation_painn.py:23` | `--backbone-model`, `--cutoff` |
| `build_extractor` | `trainers/solvation_painn.py:28` | extractor from CLI arguments |
| `main` | `trainers/solvation_painn.py:33` | PaiNN solvation CLI |
| `model_config` | `trainers/solvation_nequip.py:27` | NequIP/Allegro config reusing the model dicts of nequip_wrapper |
| `build_graph_model` | `trainers/solvation_nequip.py:34` | nequip model from a config dict |
| `NequipExtractor.graph_inputs` | `trainers/solvation_nequip.py:49` | AtomicData-style inputs with type indices |
| `NequipExtractor.forward` | `trainers/solvation_nequip.py:56` | scalar node features of the output-hidden layer |
| `build_nequip` | `trainers/solvation_nequip.py:60` | fresh NequIP extractor |
| `add_args` | `trainers/solvation_nequip.py:69` | `--r-max`, `--avg-num-neighbors` |
| `build_extractor` | `trainers/solvation_nequip.py:74` | extractor from CLI arguments |
| `main` | `trainers/solvation_nequip.py:78` | NequIP solvation CLI |
| `AllegroExtractor.forward` | `trainers/solvation_allegro.py:17` | final edge latents summed onto the center atom |
| `build_allegro` | `trainers/solvation_allegro.py:23` | fresh Allegro extractor |
| `build_extractor` | `trainers/solvation_allegro.py:29` | extractor from CLI arguments |
| `main` | `trainers/solvation_allegro.py:33` | Allegro solvation CLI |
| `build_backbone` | `trainers/solvation_equiformer.py:36` | fresh EquiformerV2 backbone, no periodic boundary |
| `EquiformerExtractor.forward` | `trainers/solvation_equiformer.py:55` | l=0 channels of the final node embedding |
| `add_args` | `trainers/solvation_equiformer.py:65` | `--num-layers`, `--sphere-channels`, `--max-radius` |
| `build_extractor` | `trainers/solvation_equiformer.py:72` | extractor from CLI arguments |
| `main` | `trainers/solvation_equiformer.py:76` | EquiformerV2 solvation CLI |

EquiformerV2 invariance, measured: the backbone is exactly invariant to proper rotations (1e-14 in float64 at grid_resolution 32) but only to SO(3), not O(3): mirror images give different outputs (3.4e-5 head output, 2e-3 in a node feature on one fixture molecule), so tests must draw rotations with det +1. The remaining error is aliasing of the pointwise grid MLP on the S2 grid, which falls with `grid_resolution` (float64, lmax 2: 9e-7 at 8, 1.4e-8 at 12, 2e-10 at 18, 1e-15 at 32; lmax 3 default config at 24: 5e-10); in float32 the floor is 1.2e-7, so the test tolerance is 1e-6.
