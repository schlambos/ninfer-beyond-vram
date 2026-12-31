# Weight compression in transport

Lossless codecs reduce the bytes that cross PCIe or sit in RAM without changing any weight. The GPU
or CPU decodes them back to the exact original bits. NInfer - Beyond VRAM (NBV) uses them where a
link or a memory tier is the bottleneck. They are not quantization; see [quantization](quantization.md)
for lossy formats.

## MXFP4 scale codecs (`nemochonk-3090`)

MXFP4 experts store E2M1 nibbles with one E8M0 scale per block. In NemoChonk's experts the scales are
overwhelmingly two-valued (98.2% of scale bytes).

- **PAL2-bitmap (`--expert-pal2`).** A palette-and-bitmap encoding of the scales over raw nibbles,
  ratio 0.9637. It allowed 8,618 pinned host experts.
- **PAL1-2level (`--expert-pal1`, `f00254251`).** Per-warp prefix tables, ratio 0.9527. It supersedes
  PAL2 and frees about 0.52 GiB more.

Both decode inline in the narrow and grouped kernels and in the AVX2 CPU rows, with no staging pass,
and preserve signed zero.

Measured dead ends on this model: separate-kernel entropy coders (rANS, Huffman) for expert nibbles.
Sign bits are incompressible, inline codecs already reach within 4.2% of the entropy limit, and a
162.8 GB/s GPU Huffman decoder still lost to raw PCIe transfer at decode batch sizes, measured on the
earlier PCIe 3.0 host. The branch also carries a BF16 embedding rANS codec (`51c92c2c4`, 514 MiB
saved) and an `NMR1` expert codec that is off by default.

## Lossless FFN transport (Glimmer)

On `glimmer-aw1-ada-native`, the Q4_K FFN rows sent to the GPU are Huffman coded
(`NINFER_FFN_TRANSPORT=huffman`, `76ea7108b`). Weight bytes fell 12.52%, GPU-resident FFN matrices
rose from 33 to 36, all 80,990,208 blocks restored byte for byte and all 3,616 matched greedy decisions
stayed identical. `efa7bdd0c` overlaps the next gate's restoration with the down projection. A
byte-exact 134-byte split layout (`split134`) remains selectable.

## Lossless, lossy and lenient

| Kind | Changes outputs? | Examples |
|---|---|---|
| Lossless codecs | No | PAL1/PAL2 scales, Huffman FFN rows |
| Lossy weights | Yes, measured | `--dense-bits mixed`, six-bit STQ dense, mixed-precision Candidate D, Q6_K head repack |
| Lenient decoding | Yes, measured | Glimmer's `NINFER_SPEC_LENIENT_DELTA` |

[Back to the NBV overview](../../../README.md)
