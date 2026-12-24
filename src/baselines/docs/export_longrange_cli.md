# export_longrange_cli

Command line for the E2 exporters of `longrange_export.py`; one call writes `train.xyz`, `val.xyz`, `test.xyz` and `split.json` for one registry export name.

```
python -m baselines.export.longrange_cli --list
```

```
python -m baselines.export.longrange_cli NAME [--data-root DIR] [--out DIR] [--seed 0]
```

- The names are the registry's `DatasetSpec.name` values (so `$S/exports/<name>` is what the jobs look for): `dimer_{CC,CA,PA,CP,PP,AA}_fixed_train_test`, `sn2_dissimilar_90_10`, `random_charges_random_80_10_10`, `nacl_liquid_mlab_80_10_10`, `ko_{c10,ag3,nacl,aumgo}_random_90_10`, `water_random_80_10_10`, `water_rpbe_test_50`, `dipeptides_glu_arg_test` (from `spice/SPICE.hdf5`) and `dipeptides_crosscheck` (the three cace-lr-fit xyz files).
- `--data-root` defaults to `$EQFSA_DATA_ROOT`, else `$HOME/scratch/data`; `--out` defaults to `<data-root>/../exports/NAME`; `--seed` feeds `ExportConfig` (carved val and test splits, Ko random split).
- A missing input file exits 2 with `error: missing input file for NAME: PATH`; success prints `NAME: {'train': n, 'val': n, 'test': n} -> OUT`. `--list` prints each name with its input files.

| Function | Location | Implements |
|---|---|---|
| `export_names` | export/longrange_cli.py:22 | export name to input files relative to the data root |
| `run_export` | export/longrange_cli.py:39 | checks the inputs, calls the matching `export_*` function |
| `default_data_root` | export/longrange_cli.py:66 | `$EQFSA_DATA_ROOT` or `$HOME/scratch/data` |
| `build_parser` | export/longrange_cli.py:72 | arguments |
| `main` | export/longrange_cli.py:86 | CLI |
