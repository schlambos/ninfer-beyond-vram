# Model support in NBV

NInfer - Beyond VRAM (NBV) inherits every model family from upstream NInfer-all. This page lists only
the models NBV has worked on and where that work lives. For everything else, see upstream's
[model catalog](https://github.com/schlambos/ninfer-beyond-vram/blob/nemochonk-3090/docs/models.md).

## Status

| Model | Type | Branch | Implementation SHA | Status |
|---|---|---|---|---|
| NemoChonk Nano 95B-A7B Preview | MoE, 95.2B total, about 7B active | `nemochonk-3090` | `5735c34b5`; benchmarked build `23fd66cc0` | Published |
| Mistral 5 Nano 95B-A7B Unbound (RTX 3090) | Same geometry, nokeep fine-tune | `nemochonk-3090` | `5735c34b5` | Published; load and generation checked, not benchmarked |
| Mistral 5 Nano 95B-A7B Unbound (RTX 4070 Laptop) | Same, MXFP4 experts + six-bit STQ dense | `aw2-stq-graft` | `f5d666600` engine; `4303090bf` deployment record | Published |
| Qwen4-35B-A3B (RTX 2060 Mobile) | MoE, 35B total, 3B active | `exp/qwen4-g7-opt` | `22bca9292` | Published, experimental branch |
| Qwen4-35B-A3B (RTX 4070 Laptop) | Same | `aw2-qwen4-max-throughput` | `8a4361b40` | Published; a later local build `4082e8332` is not |
| Muse Glimmer 1.5 30B | Dense, 30B | `glimmer-aw1-ada-native` | `bc4d52dd5` | Published |
| Hy4.1 Flash | MoE with Engram | `exp/hy41-opt` | `23fd66cc0` | Earlier work only; Candidate D `1b4b29d1b` is not public |
| Xing4.1 Flash | MoE | none | `92581288a` (local) | Local experiment; not public |
| Agnes 3.1 Flash, Agnes 3.1 Pro | MoE (Qwen4-derived) | none | none | In development |

"Implementation SHA" is the commit whose code produced the documented results. Later commits on the
same branch that only add documentation do not change the engine. Check the branch's own log if it
has moved since.

## Integration snapshots

`fleet-combined` (`0b8bf0967`) and `exp/fleet-combined-build-test-20261229` (`854fc8542`) merge
work from several branches. They are integration snapshots for testing, not releases, and neither
contains the final state of every model branch above.

## Per-model guides

- [NemoChonk Preview and Unbound](models/nemochonk.md)
- [Qwen4-35B-A3B](models/qwen4.md)
- [Muse Glimmer 1.5 30B](models/glimmer.md)
- [Hy4.1 Flash](models/hy41.md)
- [Xing4.1 Flash](models/xing41.md)
- [Agnes 3.1](models/agnes31.md)

[Back to the NBV overview](../../README.md)
