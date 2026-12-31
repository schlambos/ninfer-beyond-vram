#!/usr/bin/env python3
"""The evaluation corpus manifest for the engine's scorer, over the same text streams the BF16
reference pass scored (tokenized by Pro's own tokenizer)."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--streams", type=Path, required=True)
    parser.add_argument("--hf-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(str(args.hf_root))
    (args.out / "streams").mkdir(parents=True, exist_ok=True)
    entries = []
    for path in sorted(args.streams.glob("*.txt")):
        text = path.read_text(encoding="utf-8", errors="replace")
        shutil.copyfile(path, args.out / "streams" / path.name)
        tokens = len(tokenizer(text, add_special_tokens=False)["input_ids"])
        entries.append({
            "id": path.stem,
            "domain": path.stem,
            "path": f"streams/{path.name}",
            "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
            "token_count": tokens,
            "scored_positions": max(0, tokens - 1),
        })
    manifest = {
        "corpus_id": "agnes31pro-independent-eval",
        "context_convention": "single causal sequence from position 0, disjoint windows "
                              "(context = stride), scoring positions 1..L-1",
        "streams": entries,
    }
    (args.out / "corpus.json").write_text(json.dumps(manifest, indent=1))
    print(f"wrote {args.out / 'corpus.json'} with {len(entries)} streams, "
          f"{sum(e['scored_positions'] for e in entries)} scored positions", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
