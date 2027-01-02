# Speculative decoding

Speculative decoding drafts several tokens cheaply and verifies them in one pass of the full model.
With exact verification the output equals plain decoding; only speed changes. Upstream provides
MTP, DFlash, DFlash2, DSpark, DSpine, DFly2, EAGLE-3, DMTP and n-gram lookup drafting; see the
[drafting reference](../../drafting.md) and `ninfer-serve --help` for the complete option set.

## Integrated tournament

NBV's unified trunk carries per-model and per-card drafting configurations for the proven models:

| Model | Drafting used in the proven configuration |
|---|---|
| Agnes 3.1 Pro | DFlash2 (3 drafts) + context lookup |
| Agnes 3.1 Flash | MTP (7 drafts) + context lookup |
| Mistral 5 Nano / NemoChonk Unbound | MTP (2 drafts) + context lookup |
| Inkling 2 Mini | DSpark (3 drafts, min-p 0.5) + 8-gram context lookup |

Verification is exact against the target model in these configurations. The engine also exposes
experimental draft controls (for example tree decoding, draft confidence and proposal heads) where
the artifact provides them.

## Context lookup and n-gram drafts

`--lookup-ngram N` matches the last N tokens against the sequence so far and proposes what followed;
`--lookup-draft-tokens N` sets how many tokens a round may propose. `--ngram-draft-tokens N` copies
tokens from earlier prompt, tool-result or output text that the last `--ngram-min-match` tokens
match. Both are verified alongside the main drafter and do not change greedy outputs when
verification is exact.

## Drafting controls

- `--spec` chooses the backend (`mtp`, `dflash2`, `dspark`, and others).
- `--draft-tokens`, `--draft-min-p` and `--lookup-ngram` tune the draft budget and acceptance floor.
- `--lm-head-draft` uses a stored proposal head; `--full-draft-head` forces the full head.
- `--ngram-draft-tokens 0` disables n-gram copying.

The tested values for each proven configuration are listed in [benchmarks](../benchmarks.md) and the
model guides.

[Back to the NBV overview](../../../README.md)
