# Weight compression in transport

Lossless codecs reduce the bytes crossing PCIe or sitting in RAM without changing any weight. The
GPU or CPU decodes them back to the exact original bits. NInfer - Beyond VRAM (NBV) uses them where
a link or a memory tier is the bottleneck. They are not quantization; see
[quantization](quantization.md) for lossy formats.

## What NBV distinguishes

| Kind | Changes outputs? | Examples |
|---|---|---|
| Lossless transport / codecs | No | Payload and scale codecs that restore identical weights before arithmetic |
| Lossy weights | Yes, measured | EXL3, OrbitQuant STQ, MXFP4, GGUF/IQ mixes and load-time precision options |
| Speculative decoding | No with exact verification | DFlash2, DSpark, MTP, n-gram/lookup drafts verified by the target model |

## Where lossless transport matters

- **Expert streaming and host tiers.** Experts move repeatedly between NVMe, pinned RAM and VRAM;
  lossless codecs reduce transfer bytes on the x8 / Gen3 links that bound the 8 GB and 6 GB laptops.
- **Dense and FFN transport.** Dense models stream host-side FFN rows; lossless coding and
  overlapping restoration with the previous matrix reduce the bytes and hide decode latency.
- **Correctness rule.** Any transport codec must restore the stored values bit for bit and keep
  the arithmetic's reduction order; outputs are compared against the uncoded path.

Format and layout details are in the upstream [weight conversion](../../weight-conversion.md) and
[storage layout](../../maintainer/storage-layouts.md) guides.

[Back to the NBV overview](../../../README.md)
