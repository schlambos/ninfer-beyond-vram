# Speculative decoding

Speculative decoding drafts several tokens cheaply and verifies them in one pass of the full model.
With exact verification the output equals plain decoding; only speed changes. Upstream provides MTP,
DFlash2, DMTP and n-gram lookup drafting; see upstream's
[speculative decoding guide](https://github.com/schlambos/ninfer-beyond-vram/blob/nemochonk-3090/docs/drafting.md).
NInfer - Beyond VRAM (NBV) tunes it per model and card, and in one place relaxes it.

## Per branch

| Branch | Drafting | Verification |
|---|---|---|
| `nemochonk-3090` | Off. MTP, adaptive MTP and context lookup were all slower on 32 GB RAM: drafting more than doubled file-backed expert traffic | Not applicable |
| `aw2-stq-graft` | Off (`--spec none`). It was faster than drafting on this machine | Not applicable |
| `exp/qwen4-g7-opt`, `aw2-qwen4-max-throughput` | MTP, 7 drafts, min-p 0.8, plus 8-gram lookup with 7 drafts | Exact |
| `glimmer-aw1-ada-native` | DFlash2 draft tree with a 3/4-bit STQ drafter | Exact by default; lenient when `NINFER_SPEC_LENIENT_DELTA` is set |

## Proxy LM head for proposals (Qwen4)

On Qwen4 the 248,320-token output head is a large share of each step. `8a4361b40` adapts Basalt-Ada's
proxy head: an INT8 tensor-core pass over a 2-bit proxy picks candidates, and an exact Q6_K pass
rescores them. It serves MTP proposals, target verification and DFlash2 selection, and falls back to
the full Q6_K head for log-probabilities, grammars, penalties and wide sampling. The tested proposal
and verification paths matched the exact head's top choices.

`22bca9292` on the RTX 2060 narrows its use: the proxy only serves greedy MTP proposals, and target
scoring always uses the full head. `ea961114c` made the proxy run on Turing.

Verification width matters. On the RTX 4070 Laptop, eight drafts pushed verification past an
eight-column kernel limit and fell back to a slower path that also broke exactness, so seven is the
setting.

## Lenient acceptance (Glimmer only)

`NINFER_SPEC_LENIENT_DELTA=<d>` (`344d43b12`) accepts a drafted token when its softcapped logit is
within `d` of the target's first choice, at temperature 0 with BF16 logits. This is **not** exact
verification and changes outputs. Two later commits bound it:

- `2aa90c61e` adds `NINFER_SPEC_MIN_TOP1_PCT`: once a request's share of exact first choices on the
  verified path would fall below the percentage, substitutions stop for that request.
- `76ea7108b` prefers paths with longer exact suffixes (`NINFER_SPEC_SUFFIX_REGRET`).

The Glimmer deployment uses delta 2.10 with a 97% limit. Its measured cost is in
[Glimmer quality](../models/glimmer.md#quality). No other branch uses lenient acceptance; the Qwen4
work explicitly rejected relaxed acceptance.

[Back to the NBV overview](../../../README.md)
