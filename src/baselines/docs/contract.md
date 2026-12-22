# contract

Model interface shared by every baseline, add-on, standalone model and Eq-FSA: a `Batch` in, a `ModelOutput` out, models registered by name, and one conformance test that all of them must pass. Eq-FSA is a placeholder that raises `ModelNotWired` until `eqfsa_stub.py` is replaced by a real adapter.

| Function | Location | Implements |
|---|---|---|
| `Batch.num_graphs` | `batch.py:21` | B, the number of graphs in the batch |
| `Batch.replace` | `batch.py:24` | copy with some fields swapped |
| `Batch.validate` | `batch.py:27` | shapes (N,3), (N,), (N,), (B,3,3), (B,3), (B,); pbc is bool |
| `collate` | `batch.py:53` | stacks per-structure dicts into a `Batch` |
| `energy_and_forces` | `batch.py:70` | F = sign * dE/dr by autograd; sign = -1 for a correct model |
| `register` | `registry.py:13` | name to factory; duplicate names are rejected |
| `names` | `registry.py:23` | sorted registered names |
| `build` | `registry.py:27` | instantiate a registered model by name |
| `Result.ok` | `conformance.py:20` | error within the dtype tolerance |
| `make_test_batch` | `conformance.py:24` | 3 graphs: fully periodic, slab, molecule with charge |
| `run_checks` | `conformance.py:49` | shapes, dtype, force = -grad E, rotation, translation, permutation, lattice-shift |
| `assert_conforms` | `conformance.py:95` | raises `AssertionError` naming each failed check |
| `ToyPairModel.energy` | `toy.py:20` | minimum-image Gaussian pair energy plus charge term |
| `ToyPairModel.forward` | `toy.py:34` | contract-conforming forward; `force_sign=+1` is the deliberately broken variant |
| `build_toy_pair` | `toy.py:39` | factory registered as `toy_pair` |
| `build_eqfsa` | `eqfsa_stub.py:14` | factory registered as `eqfsa`; raises `ModelNotWired` |

Tolerances are relative to max(1, |reference|): 1e-12 in float64 and 1e-5 in float32, against measured toy errors of 3e-16 and 2e-7.

The provenance block of `metrics.json` is written by `provenance_block` in `evaluation/run_eval.py`.
