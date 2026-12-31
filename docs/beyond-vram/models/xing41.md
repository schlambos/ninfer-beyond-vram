# Xing4.1 Flash on NBV

[Xing4.1 Flash](https://huggingface.co/XingChen-AGI/Xing4.1-Flash) is a MoE model: three dense
layers, then 42 MoE layers with 256 routed experts each and eight chosen per token, plus a shared
path. NInfer - Beyond VRAM (NBV) ran it as a local experiment on the RTX 3090 (24 GB VRAM, 30 GiB RAM).

**Nothing here is publicly reproducible.** The source (local commit `92581288a`, built on the Hy4.1
Ampere work) is not on GitHub, and the artifact is a local conversion.

## What was demonstrated

- A native NInfer implementation that loads and serves the official checkpoint (layers 0–44; the
  optional layer 45 MTP block was not used) from a 111.98 GiB mixed-STQ artifact.
- Perplexity 4.786379 against 4.689538 for a local BF16 reference on the same material (+2.065%).
  6,099 of 6,927 positions chose the same first token as BF16, and 6,849 had BF16's choice within the
  top five.
- About 5 generated tok/s on a short request with thinking off (4.977), and about 4.8 with thinking
  on, excluding inserted control tokens.
- On the short request, 31.74% of unique expert deliveries came from storage, 301.77 GB of reads in
  57 s. Storage traffic is the main engineering target; no hard ceiling was established.

Practical tasks: 13 of 16 were reported correct, and inspection found factual errors even in partly
correct answers. There is no paired BF16 task result.

## Not available

No public branch, no published artifact and no launch recipe. Expert lookahead was disabled after a
startup watchdog issue, and the native layer-45 MTP block is not used.

[Back to the NBV overview](../../../README.md)
