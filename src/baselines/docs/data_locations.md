# Long-range data locations (E2)

Where each E2 file lives, with verdicts and the exact fetch commands for the cluster. The machine-readable list is `data/manifests/e2_longrange.json` (path, size, sha256, source URL, license). Pins: cace-lr-fit commit `c009da6edf720b9302b7eadfe2a00b6694dfd70c`, LES-BEC commit `aaaf016ce86953f0c5d8aa3db157d17407e6f0fe`.

## Verdicts

| Set | Verdict | Where | Frames and elements |
|---|---|---|---|
| E2a dimers | in cace-lr-fit | `fit-lode/lode-datasets/{train,test}-id{0,2,3,4,5,6}.xyz` | 10 train + 3 test frames per file, 16-24 atoms in a 30 A box; C H N O |
| E2b SN2 | elsewhere | Zenodo 10.5281/zenodo.2605341, `sn2_reactions.npz`, 119254567 bytes, md5 `bc0f4c8a9736f6df30ae3d9214f05225` | 452709 structures; H C F Cl Br I (Zenodo README, file not read) |
| E2c random charges | in cace-lr-fit (not requested) | `fit-random-charge/random_charge.xyz` | 1000 frames, 128 atoms; H and He stand for the two signs |
| E2d liquid NaCl | elsewhere | Zenodo 10.5281/zenodo.13985980, `ML_AB_NaCl_liquid` (VASP ML_AB format, needs a converter) | 1014 configs, 64 Na + 64 Cl (header read) |
| E2e Ko et al. | in cace-lr-fit, all four systems | `fit-4hdnnp-carbon-chain/both.xyz`, `fit-4hdnnp-Ag-cluster/Ag-cluster.xyz`, `fit-4hdnnp-NaCl/NaCl.xyz`, `fit-4hdnnp-Au2-MgO-Al/Au-MgO-Al.xyz.zip` | 10019 + 11013 + 5000 + 5000 frames |
| E2f bulk water | in cace-lr-fit (revPBE0-D3 set); RPBE-D3 set elsewhere | `fit-water/water.xyz`; `LES-BEC/water/training_set/H2O_RPBE-D3.xyz` | 1593 frames and 654 frames, 64 H2O each; H O |
| E2g dipeptides | our SPICE export, no download | `$HOME/scratch/data/spice/SPICE.hdf5` | cace-lr-fit also has the split files: 495 train + 55 val + 50 test frames, C H N O |
| E2h phosphorene | partly found, exfoliation curve still missing | Zenodo 10.5281/zenodo.4003703, `P_GAP_20_fitting_data.xyz` | 4798 frames, P; 87 phosphorene sheets, none is an exfoliation scan |

## Answers to the open questions in EXPERIMENTS.md

- Dimer file ids: each frame carries a `label` field. id0 is CC (charge +1/-1), id2 CA (+1/0), id3 PA (0/0), id4 CP (-1/0), id5 PP (0/0), id6 AA (0/0). There is no id1. Letters give the class of monomer A then B (C charged, P polar, A apolar), taken from the `label`, `chargeA` and `chargeB` fields. Train distances run from about 4.2-6.6 A up to 10.9-12.2 A and test from about 12.1-13.1 A to 15 A, so "train 5-12 A" is approximate and differs per class.
- `fit-4hdnnp-NaCl/NaCl.xyz` is the cluster set, not the liquid: 5000 frames of Na8Cl8 and Na9Cl8 (16 or 17 atoms, no periodicity). It is Ko et al. data, and its script splits 90/10 with seed 1.
- Ko et al. systems are all present: C10H2 and C10H3 (`both.xyz`), Ag3 with total charge -1 and +1, Na8Cl8 and Na9Cl8, Au2 on MgO(001) undoped and Al-doped (inside the zip, 68133776 bytes unzipped).
- `fit-water/water.xyz` is the 1593-frame, 64-molecule bulk water set (192 atoms, energies and forces), identical to `fit-water-timing/water.xyz`. The RPBE-D3 set with 604 train and 50 test is a different file, in LES-BEC (654 frames); the file does not say which frames are the 50 test frames.
- Liquid NaCl is Zenodo 13985980 (Faller, Kaltak, Kresse). The repo README does not name a data file for it.
- Phosphorene: Zenodo 4003703 is the GAP-20 training database. It has no interlayer-separation scan with fixed layers, so the E2h reference curve (DFT + MBD energies along [010]) is still missing. The collaborator needs the supplementary data of Deringer, Caro, Csanyi, Nat. Commun. 11, 5461 (2020), doi 10.1038/s41467-020-19168-z, or must compute the curve.

## Licenses

cace-lr-fit and LES-BEC: CC BY-NC 4.0 per their README files (no LICENSE file in either; academic use allowed). Zenodo records 2605341, 13985980 and 4003703: CC BY 4.0 per the Zenodo API. The upstream terms of the Ko et al. and dimer data are not stated in the repo.

## Fetch list

Run on the cluster, one command at a time, from any directory. Every download is followed by its check; stop if a check does not print `OK`. SN2 only has an md5 from Zenodo, so record the printed sha256 and report it back.

### longrange/e2a_dimers

```bash
mkdir -p $HOME/scratch/data/longrange/e2a_dimers
```
```bash
wget -q -O $HOME/scratch/data/longrange/e2a_dimers/train-id0.xyz 'https://raw.githubusercontent.com/BingqingCheng/cace-lr-fit/c009da6edf720b9302b7eadfe2a00b6694dfd70c/fit-lode/lode-datasets/train-id0.xyz'
```
```bash
echo "95bd72b694a7acbc0833e282d2d02777ef2b7b3560d9633aeddeb8fb0659bc75  $HOME/scratch/data/longrange/e2a_dimers/train-id0.xyz" | sha256sum -c -
```
```bash
wget -q -O $HOME/scratch/data/longrange/e2a_dimers/test-id0.xyz 'https://raw.githubusercontent.com/BingqingCheng/cace-lr-fit/c009da6edf720b9302b7eadfe2a00b6694dfd70c/fit-lode/lode-datasets/test-id0.xyz'
```
```bash
echo "2ddb04de09d5895b4d6a6efa43c014d63ff6888542742d4664cfc65b07f52466  $HOME/scratch/data/longrange/e2a_dimers/test-id0.xyz" | sha256sum -c -
```
```bash
wget -q -O $HOME/scratch/data/longrange/e2a_dimers/train-id2.xyz 'https://raw.githubusercontent.com/BingqingCheng/cace-lr-fit/c009da6edf720b9302b7eadfe2a00b6694dfd70c/fit-lode/lode-datasets/train-id2.xyz'
```
```bash
echo "1eb54402014aa9c8b0dc7c2ad39e5864dcc7c670c01680c0a602e2ccf6bf8945  $HOME/scratch/data/longrange/e2a_dimers/train-id2.xyz" | sha256sum -c -
```
```bash
wget -q -O $HOME/scratch/data/longrange/e2a_dimers/test-id2.xyz 'https://raw.githubusercontent.com/BingqingCheng/cace-lr-fit/c009da6edf720b9302b7eadfe2a00b6694dfd70c/fit-lode/lode-datasets/test-id2.xyz'
```
```bash
echo "9d1536208642bcd7677d50bdacff993ac990c7e61a916f7f3667b0af6a742464  $HOME/scratch/data/longrange/e2a_dimers/test-id2.xyz" | sha256sum -c -
```
```bash
wget -q -O $HOME/scratch/data/longrange/e2a_dimers/train-id3.xyz 'https://raw.githubusercontent.com/BingqingCheng/cace-lr-fit/c009da6edf720b9302b7eadfe2a00b6694dfd70c/fit-lode/lode-datasets/train-id3.xyz'
```
```bash
echo "5a1657f4617e363fb9a5501ce31a8bd3570f28651b3ab7f630ed976ed9b7f2e5  $HOME/scratch/data/longrange/e2a_dimers/train-id3.xyz" | sha256sum -c -
```
```bash
wget -q -O $HOME/scratch/data/longrange/e2a_dimers/test-id3.xyz 'https://raw.githubusercontent.com/BingqingCheng/cace-lr-fit/c009da6edf720b9302b7eadfe2a00b6694dfd70c/fit-lode/lode-datasets/test-id3.xyz'
```
```bash
echo "008713373fe4733a43866bf5f653b2f2b1fb7851efd32a8dc5c2492968e4398b  $HOME/scratch/data/longrange/e2a_dimers/test-id3.xyz" | sha256sum -c -
```
```bash
wget -q -O $HOME/scratch/data/longrange/e2a_dimers/train-id4.xyz 'https://raw.githubusercontent.com/BingqingCheng/cace-lr-fit/c009da6edf720b9302b7eadfe2a00b6694dfd70c/fit-lode/lode-datasets/train-id4.xyz'
```
```bash
echo "fff2db5cb7a29eb4b6128224abecd0e50f167bdf46f92219ac2cb791c91eff4b  $HOME/scratch/data/longrange/e2a_dimers/train-id4.xyz" | sha256sum -c -
```
```bash
wget -q -O $HOME/scratch/data/longrange/e2a_dimers/test-id4.xyz 'https://raw.githubusercontent.com/BingqingCheng/cace-lr-fit/c009da6edf720b9302b7eadfe2a00b6694dfd70c/fit-lode/lode-datasets/test-id4.xyz'
```
```bash
echo "8a213f794e25170c9d465aa91552a338314ce36b8b6df7e5e8951ba9b9e5c902  $HOME/scratch/data/longrange/e2a_dimers/test-id4.xyz" | sha256sum -c -
```
```bash
wget -q -O $HOME/scratch/data/longrange/e2a_dimers/train-id5.xyz 'https://raw.githubusercontent.com/BingqingCheng/cace-lr-fit/c009da6edf720b9302b7eadfe2a00b6694dfd70c/fit-lode/lode-datasets/train-id5.xyz'
```
```bash
echo "92da992cb35ff3184242ea4b4bed6063c77786525216cc937f0adaaa0c74cdb2  $HOME/scratch/data/longrange/e2a_dimers/train-id5.xyz" | sha256sum -c -
```
```bash
wget -q -O $HOME/scratch/data/longrange/e2a_dimers/test-id5.xyz 'https://raw.githubusercontent.com/BingqingCheng/cace-lr-fit/c009da6edf720b9302b7eadfe2a00b6694dfd70c/fit-lode/lode-datasets/test-id5.xyz'
```
```bash
echo "e266c1d8ea3ff7bdff0c239759621a777243e5cdcec28448dad2c66cf7c107bc  $HOME/scratch/data/longrange/e2a_dimers/test-id5.xyz" | sha256sum -c -
```
```bash
wget -q -O $HOME/scratch/data/longrange/e2a_dimers/train-id6.xyz 'https://raw.githubusercontent.com/BingqingCheng/cace-lr-fit/c009da6edf720b9302b7eadfe2a00b6694dfd70c/fit-lode/lode-datasets/train-id6.xyz'
```
```bash
echo "aadc27e9dc8a5e3c64d286d9167dec66bd5c772baf700083883d4b5a42291ae1  $HOME/scratch/data/longrange/e2a_dimers/train-id6.xyz" | sha256sum -c -
```
```bash
wget -q -O $HOME/scratch/data/longrange/e2a_dimers/test-id6.xyz 'https://raw.githubusercontent.com/BingqingCheng/cace-lr-fit/c009da6edf720b9302b7eadfe2a00b6694dfd70c/fit-lode/lode-datasets/test-id6.xyz'
```
```bash
echo "387130584eece4efc471a55f87fb31014e1ae57c5e629419357f5bc7c846b079  $HOME/scratch/data/longrange/e2a_dimers/test-id6.xyz" | sha256sum -c -
```

### longrange/e2e_ko

```bash
mkdir -p $HOME/scratch/data/longrange/e2e_ko
```
```bash
wget -q -O $HOME/scratch/data/longrange/e2e_ko/NaCl.xyz 'https://raw.githubusercontent.com/BingqingCheng/cace-lr-fit/c009da6edf720b9302b7eadfe2a00b6694dfd70c/fit-4hdnnp-NaCl/NaCl.xyz'
```
```bash
echo "dbdf73f5ad891a9ca9682327fd13ecadd9540eb7e5ef578b4f5bd274298a9fe6  $HOME/scratch/data/longrange/e2e_ko/NaCl.xyz" | sha256sum -c -
```
```bash
wget -q -O $HOME/scratch/data/longrange/e2e_ko/Ag-cluster.xyz 'https://raw.githubusercontent.com/BingqingCheng/cace-lr-fit/c009da6edf720b9302b7eadfe2a00b6694dfd70c/fit-4hdnnp-Ag-cluster/Ag-cluster.xyz'
```
```bash
echo "02e6340863a69c6034e80adf50fc7c2b36c4db9d4f821dcb7d2cf6bdc7668202  $HOME/scratch/data/longrange/e2e_ko/Ag-cluster.xyz" | sha256sum -c -
```
```bash
wget -q -O $HOME/scratch/data/longrange/e2e_ko/both.xyz 'https://raw.githubusercontent.com/BingqingCheng/cace-lr-fit/c009da6edf720b9302b7eadfe2a00b6694dfd70c/fit-4hdnnp-carbon-chain/both.xyz'
```
```bash
echo "b70103430458c735cbdc7dc95a04e88a56488cc9315cf3427c8e728c512b033d  $HOME/scratch/data/longrange/e2e_ko/both.xyz" | sha256sum -c -
```
```bash
wget -q -O $HOME/scratch/data/longrange/e2e_ko/Au-MgO-Al.xyz.zip 'https://raw.githubusercontent.com/BingqingCheng/cace-lr-fit/c009da6edf720b9302b7eadfe2a00b6694dfd70c/fit-4hdnnp-Au2-MgO-Al/Au-MgO-Al.xyz.zip'
```
```bash
echo "0abeb077de5162915d4cd10b5487e97f641b447c656718285e7abea0d67fb00b  $HOME/scratch/data/longrange/e2e_ko/Au-MgO-Al.xyz.zip" | sha256sum -c -
```
```bash
unzip -n -d $HOME/scratch/data/longrange/e2e_ko $HOME/scratch/data/longrange/e2e_ko/Au-MgO-Al.xyz.zip
```
```bash
echo "a51026b8e86175c3b6017fff9de50c59dea30f2378ee09a98525a1fbd12b52df  $HOME/scratch/data/longrange/e2e_ko/Au-MgO-Al.xyz" | sha256sum -c -
```

### longrange/e2f_water

```bash
mkdir -p $HOME/scratch/data/longrange/e2f_water
```
```bash
wget -q -O $HOME/scratch/data/longrange/e2f_water/water.xyz 'https://raw.githubusercontent.com/BingqingCheng/cace-lr-fit/c009da6edf720b9302b7eadfe2a00b6694dfd70c/fit-water/water.xyz'
```
```bash
echo "a7a0d2ce9cb0663cc6720a44949822abeb55520c05578cf62775a553ec851282  $HOME/scratch/data/longrange/e2f_water/water.xyz" | sha256sum -c -
```

### longrange/e2c_random_charge

```bash
mkdir -p $HOME/scratch/data/longrange/e2c_random_charge
```
```bash
wget -q -O $HOME/scratch/data/longrange/e2c_random_charge/random_charge.xyz 'https://raw.githubusercontent.com/BingqingCheng/cace-lr-fit/c009da6edf720b9302b7eadfe2a00b6694dfd70c/fit-random-charge/random_charge.xyz'
```
```bash
echo "433da0c793d9e041dbe2c5aecb746c12f4e9c9c75a5169c2a96ba5adcfbbf93e  $HOME/scratch/data/longrange/e2c_random_charge/random_charge.xyz" | sha256sum -c -
```

### longrange/e2g_dipeptides_crosscheck

```bash
mkdir -p $HOME/scratch/data/longrange/e2g_dipeptides_crosscheck
```
```bash
wget -q -O $HOME/scratch/data/longrange/e2g_dipeptides_crosscheck/spice-dipep-dipolar_train.xyz 'https://raw.githubusercontent.com/BingqingCheng/cace-lr-fit/c009da6edf720b9302b7eadfe2a00b6694dfd70c/fit-dipeptides/data/spice-dipep-dipolar_train.xyz'
```
```bash
echo "17a66d7c3a26fd40ddd664b7724476f2e42a6fd1bd4c5c47b020531036696621  $HOME/scratch/data/longrange/e2g_dipeptides_crosscheck/spice-dipep-dipolar_train.xyz" | sha256sum -c -
```
```bash
wget -q -O $HOME/scratch/data/longrange/e2g_dipeptides_crosscheck/spice-dipep-dipolar_val.xyz 'https://raw.githubusercontent.com/BingqingCheng/cace-lr-fit/c009da6edf720b9302b7eadfe2a00b6694dfd70c/fit-dipeptides/data/spice-dipep-dipolar_val.xyz'
```
```bash
echo "6fa1e34400e7df53ae309c0fdf28112dad4b904591633f4c54d9031f04f8e389  $HOME/scratch/data/longrange/e2g_dipeptides_crosscheck/spice-dipep-dipolar_val.xyz" | sha256sum -c -
```
```bash
wget -q -O $HOME/scratch/data/longrange/e2g_dipeptides_crosscheck/spice-dipep-dipolar_test.xyz 'https://raw.githubusercontent.com/BingqingCheng/cace-lr-fit/c009da6edf720b9302b7eadfe2a00b6694dfd70c/fit-dipeptides/data/spice-dipep-dipolar_test.xyz'
```
```bash
echo "f1e378d2dba06147844c9977b2dae960cf6354c92c874fa7c05d2fb19c512dec  $HOME/scratch/data/longrange/e2g_dipeptides_crosscheck/spice-dipep-dipolar_test.xyz" | sha256sum -c -
```

### longrange/e2f_water_rpbe

```bash
mkdir -p $HOME/scratch/data/longrange/e2f_water_rpbe
```
```bash
wget -q -O $HOME/scratch/data/longrange/e2f_water_rpbe/H2O_RPBE-D3.xyz 'https://raw.githubusercontent.com/BingqingCheng/LES-BEC/aaaf016ce86953f0c5d8aa3db157d17407e6f0fe/water/training_set/H2O_RPBE-D3.xyz'
```
```bash
echo "92c897cee8a13cd6c617be724f5bad0086f5cbda8a352bebfab11c9defc5126c  $HOME/scratch/data/longrange/e2f_water_rpbe/H2O_RPBE-D3.xyz" | sha256sum -c -
```

### longrange/e2d

```bash
mkdir -p $HOME/scratch/data/longrange/e2d
```
```bash
wget -q -O $HOME/scratch/data/longrange/e2d/ML_AB_NaCl_liquid 'https://zenodo.org/api/records/13985980/files/ML_AB_NaCl_liquid/content'
```
```bash
echo "6fcc0e40a0e75da53356152eca06712520fdc6797bb397086404fe419a251cca  $HOME/scratch/data/longrange/e2d/ML_AB_NaCl_liquid" | sha256sum -c -
```

### longrange/e2h

```bash
mkdir -p $HOME/scratch/data/longrange/e2h
```
```bash
wget -q -O $HOME/scratch/data/longrange/e2h/P_GAP_20_fitting_data.xyz 'https://zenodo.org/api/records/4003703/files/P_GAP_20_fitting_data.xyz/content'
```
```bash
echo "ab30590180688bfceb9be8fd7231d469a8cc1eb71b570eeb1b2084b924083590  $HOME/scratch/data/longrange/e2h/P_GAP_20_fitting_data.xyz" | sha256sum -c -
```

### longrange/e2b

```bash
mkdir -p $HOME/scratch/data/longrange/e2b
```
```bash
wget -q -O $HOME/scratch/data/longrange/e2b/sn2_reactions.npz 'https://zenodo.org/api/records/2605341/files/sn2_reactions.npz/content'
```
```bash
echo "bc0f4c8a9736f6df30ae3d9214f05225  $HOME/scratch/data/longrange/e2b/sn2_reactions.npz" | md5sum -c -
```
```bash
sha256sum $HOME/scratch/data/longrange/e2b/sn2_reactions.npz
```
