# Reproduction references

`src/baselines/repro/references.yaml` holds the reference values for gates G1-G6 and the license of every data and code source. These values are for gates only and are never quoted in results tables.

Check the file schema with:

```
python3 src/baselines/tests/test_references.py
```

Each reference has `value`, `unit`, `source` (paper, table, link), `verified` and `notes`. Only `verified: true` entries can gate. `value: null` marks a number the gate computes itself (`value_kind: computed`) or one still to be set.

## Gate entries

| Gate | Entry | Value | Source | Verified |
|---|---|---|---|---|
| G1 | SchNet QM9 U0 | 14 meV | SchNet JCP 2018, Table I | yes |
| G1 | PaiNN QM9 U0 | 5.85 meV | PaiNN, Table II | yes |
| G2 | MACE aspirin energy, force | 2.2 meV, 6.6 meV/A | MACE, Table 1 | yes |
| G2 | NequIP aspirin energy, force | 2.3 meV, 8.2 meV/A | MACE Table 1 (NequIP column) | no |
| G3 | LES shipped checkpoints | computed on cluster | cace-lr-fit repository | yes (files exist) |
| G4 | RSA random charges and NaCl, SR and LR (8 numbers) | see YAML | RSA Table I | yes |
| G5 | 4G-HDNNP C10H2 and C10H3+ (4 numbers) | see YAML | Ko et al., arXiv v1 Table I | no |
| G5 | numbers from two later papers | not located | none | no |
| G6 | GAFF MAE and RMSE | recomputed from file | FreeSolv v0.52 | yes |
| G6 | GNN band, MoleculeNet random split | to be set | MoleculeNet | no |

## Unverified items a human must check

- G2 NequIP: read the NequIP paper (Batzner et al., Nat. Commun. 2022) or its rMD17 supplement for the aspirin numbers and the recipe.
- G5 4G-HDNNP: compare the arXiv v1 Table I values with the published Nat. Commun. Table 1 (the publisher site and PMC blocked automated access), and name the two later papers.
- G6 GNN band: read the MoleculeNet FreeSolv table and the source of the 0.6 kcal/mol noise floor.

## Licenses

All of cace-lr-fit, LES and CACE are CC BY-NC 4.0 (LES algorithm has a provisional patent, academic use unrestricted). Verified: SN2 Zenodo, FreeSolv (CC BY 4.0), QM9 and ANI-1x (CC0), RSA repo, MACE, NequIP, Allegro, SchNetPack (MIT), torch-pme, featomic, metatrain, metatomic-torch, metatensor-torch (BSD-3, package metadata read), the LOREM paper and its Zenodo archive and the Ko et al. paper (CC BY 4.0), RuNNer (GPL-3) and n2p2 (GPL-3.0-or-later).

Unknown or unverified, needs a human: Solv@TUM, MD22, rMD17, SPICE data record, openCOSMO-RS, ORCA 6, fairchem/EquiformerV2, Ewald message passing code, RSA paper text license.
