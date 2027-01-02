# NInfer - Beyond VRAM documentation

NBV is developed on one branch, `nbv-trunk` (the repository default and only active branch). The
same `.ninfer` artifact works with the CLI, the HTTP server and the benchmark tools.

## NBV guides

- [NBV documentation index](beyond-vram/README.md)
- [Getting started with NBV](beyond-vram/getting-started.md) — clone, build, get weights and launch.
- [NBV architecture](beyond-vram/architecture.md) — memory tiers, native kernels and interfaces.
- [Tested hardware](beyond-vram/hardware.md) — complete tested machine configurations.
- [Model support](beyond-vram/model-support.md) — proven configurations and compiled families.
- [NBV benchmarks](beyond-vram/benchmarks.md) — verified performance measurements.

## Model guides

- [Agnes 3.1](beyond-vram/models/agnes31.md)
- [Mistral 5 Nano / NemoChonk Unbound](beyond-vram/models/nemochonk.md)
- [Inkling 2 Mini](beyond-vram/models/inkling2.md)
- [InfiX-V1-preview](beyond-vram/models/infix-v1.md)
- [Qwen4-35B-A3B](beyond-vram/models/qwen4.md)
- [Muse Glimmer 1.5](beyond-vram/models/glimmer.md)
- [Hy4.1 Flash](beyond-vram/models/hy41.md)
- [Xing4.1 Flash](beyond-vram/models/xing41.md)

## Engineering notes

- [Expert residency](beyond-vram/engineering/expert-residency.md)
- [Hybrid CPU/GPU inference](beyond-vram/engineering/hybrid-inference.md)
- [Speculative decoding](beyond-vram/engineering/speculative-decoding.md)
- [Quantization](beyond-vram/engineering/quantization.md)
- [Weight compression in transport](beyond-vram/engineering/weight-compression.md)
- [Numerical fidelity](beyond-vram/engineering/numerical-fidelity.md)

## Inherited engine and API reference

NBV keeps the engine, CLI and HTTP server interfaces of upstream
[iamwavecut/ninfer-all](https://github.com/iamwavecut/ninfer-all). These inherited reference guides
describe those interfaces; model and launcher examples in upstream-derived pages may refer to
upstream artifacts or upstream packaging rather than NBV builds.

| Topic | Reference |
|---|---|
| Serving and HTTP API | [HTTP serving](serving.md) · [Server endpoints](server-endpoints.md) · [Chat Completions](chat-completions.md) · [Responses](responses.md) · [Messages](messages.md) · [Completion and rerank](completion.md) · [Structured output](structured-output.md) |
| CLI and options | [CLI](cli.md) · [CLI options](options.md) · [Server options](server-options.md) · [Launch configuration](configuration.md) |
| Memory, cache and scheduling | [Memory](memory.md) · [Context cache](context-cache.md) · [Scheduling](scheduling.md) · [Request logs](request-logs.md) · [Device profiles](device-profiles.md) |
| Drafting | [Drafting](drafting.md) · [Qwen4 drafting](qwen4-drafting.md) · [Flash drafting](flash-drafting.md) |
| Models and conversion | [Models](models.md) · [Weight conversion](weight-conversion.md) · [Conversion recipes](model-conversion.md) · [Qwen4 conversion](qwen4-conversion.md) · [GGUF conversion](gguf-conversion.md) · [Mistral 5](mistral5.md) · [Inkling 2](inkling2.md) |
| Maintainer references | [Maintainer guide](maintainer/README.md) · [Engine architecture](maintainer/engine-architecture.md) · [Storage layouts](maintainer/storage-layouts.md) |

## License and credit

The engine is Apache-2.0 ([LICENSE](../LICENSE)). See [CONTRIBUTORS.md](../CONTRIBUTORS.md) for
credits and `third_party/` for vendored notices.
