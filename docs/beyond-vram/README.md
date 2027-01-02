# NInfer - Beyond VRAM documentation

NBV is developed on one branch, `nbv-trunk` (the repository default and only active branch). All
guides below assume `nbv-trunk`.

## Start here

- [Getting started](getting-started.md) — clone, build, obtain or convert weights, launch and test.
- [Architecture](architecture.md) — memory tiers, native kernels, speculative decoding and scope.
- [Tested hardware](hardware.md) — the four tested configurations, including the contributor-tested
  desktop RTX 3070.
- [Model support](model-support.md) — proven fleet configurations and other compiled families.
- [Benchmarks](benchmarks.md) — verified measurements with hardware, quantization and workloads.

## Model guides

- [Agnes 3.1 Pro and Flash](models/agnes31.md)
- [Mistral 5 Nano / NemoChonk Unbound](models/nemochonk.md)
- [Inkling 2 Mini](models/inkling2.md)
- [InfiX-V1-preview](models/infix-v1.md)
- [Qwen4-35B-A3B](models/qwen4.md)
- [Muse Glimmer 1.5 30B](models/glimmer.md)
- [Hy4.1 Flash](models/hy41.md)
- [Xing4.1 Flash](models/xing41.md)

## Engineering notes

- [Expert residency](engineering/expert-residency.md)
- [Hybrid CPU/GPU inference](engineering/hybrid-inference.md)
- [Speculative decoding](engineering/speculative-decoding.md)
- [Quantization](engineering/quantization.md)
- [Weight compression in transport](engineering/weight-compression.md)
- [Numerical fidelity](engineering/numerical-fidelity.md)

## Related documentation

The inherited engine, CLI, HTTP server and conversion reference lives in the
[documentation map](../README.md). The [LICENSE](../../LICENSE) and
[CONTRIBUTORS.md](../../CONTRIBUTORS.md) cover licensing and credits.
