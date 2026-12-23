# charge_embed

SpookyNet-style total-charge embedding added to the initial atom features of SchNet and PaiNN (x0 = e_Z + e_Q), with the per-frame charge carried from export to calculator. `--charge none` in the SchNetPack wrapper is the "no charge input" row.

| Function | Location | Implements |
|---|---|---|
| `ChargeEmbedding.forward` | `charge_embed.py:19` | e_Q,i = Q * softmax_i(a[Z_i, sign Q]) * v[Z_i, sign Q] per graph; zero at Q = 0 |
| `ChargedEmbedding.set_context` | `charge_embed.py:40` | stores graph index and charge for the next embedding call |
| `ChargedEmbedding.forward` | `charge_embed.py:43` | e_Z + e_Q |
| `ChargeConditioned.forward` | `charge_embed.py:57` | reads `total_charge` from the inputs, then runs the wrapped SchNet or PaiNN |
| `build_charged_nnp` | `charge_embed.py:74` | model target for the SchNetPack experiment config; wraps the representation when `charge_mode` is `embed` |
| `make_charged_calculator` | `charge_embed.py:85` | SpkCalculator that feeds `atoms.info["total_charge"]` (default 0) to the model |
| `frame_charge` | `extxyz.py:110` | total charge of an exported frame, 0 when the field is absent |
