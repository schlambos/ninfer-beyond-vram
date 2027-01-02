"""Tokenize a prompt with the release's tokenizer files and drive ninfer-infix.

Supports raw text prompts, non-thinking and thinking chat templates, and tool declarations, and
decodes the generated token ids back to text. The engine binary itself works on token ids.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

from tokenizers import Tokenizer
from transformers import PreTrainedTokenizerFast


def load_tokenizer(tok_dir: Path, model_dir: Path):
    tok_file = tok_dir / "tokenizer.json"
    cfg_file = tok_dir / "tokenizer_config.json"
    if not tok_file.exists():
        tok_file = model_dir / "tokenizer.json"
        cfg_file = model_dir / "tokenizer_config.json"
    cfg = json.loads(cfg_file.read_text())
    def token(value):
        if isinstance(value, dict):
            return value.get("content")
        return value
    return PreTrainedTokenizerFast(
        tokenizer_file=str(tok_file),
        bos_token=token(cfg.get("bos_token")),
        eos_token=token(cfg.get("eos_token")),
        pad_token=token(cfg.get("pad_token")),
        clean_up_tokenization_spaces=bool(cfg.get("clean_up_tokenization_spaces", False)),
        chat_template=cfg.get("chat_template"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--binary", type=Path, required=True)
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--tok-dir", type=Path, required=True)
    ap.add_argument("--hf-dir", type=Path, default=Path("/content/infix_hf"))
    ap.add_argument("--mode", choices=("raw", "chat-nothink", "chat-think", "chat-tools"),
                    default="raw")
    ap.add_argument("--prompt", required=True)
    ap.add_argument("--extra-args", nargs=argparse.REMAINDER, default=[])
    ap.add_argument("--out-json", type=Path)
    args = ap.parse_args()
    tok = load_tokenizer(args.tok_dir, args.hf_dir)
    if args.mode == "raw":
        ids = tok.encode(args.prompt, add_special_tokens=False)
    else:
        thinking = args.mode in ("chat-think", "chat-tools")
        tools = None
        if args.mode == "chat-tools":
            tools = [{
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "description": "Get the current weather for a city",
                    "parameters": {
                        "type": "object",
                        "properties": {"city": {"type": "string"}},
                        "required": ["city"],
                    },
                },
            }]
        messages = [{"role": "user", "content": args.prompt}]
        rendered = tok.apply_chat_template(
            messages, tools=tools, tokenize=False, add_generation_prompt=True,
            thinking=thinking, **({"reasoning_effort": "high"} if thinking else {}))
        ids = tok.encode(rendered, add_special_tokens=False)
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as f:
        f.write(" ".join(str(x) for x in ids))
        ids_file = f.name
    with tempfile.NamedTemporaryFile("r", suffix=".txt", delete=False) as f:
        out_ids_file = f.name
    cmd = [str(args.binary), "--model", str(args.model), "--prompt-ids-file", ids_file,
           "--out-tokens-file", out_ids_file] + list(args.extra_args)
    print("$", " ".join(cmd), flush=True)
    proc = subprocess.run(cmd, capture_output=True, text=True)
    events = []
    for line in proc.stdout.splitlines():
        try:
            events.append(json.loads(line))
        except json.JSONDecodeError:
            print(line)
    if proc.returncode != 0:
        print(proc.stderr)
        sys.exit(proc.returncode)
    tokens = [int(x) for x in Path(out_ids_file).read_text().split()]
    result = {
        "mode": args.mode,
        "prompt": args.prompt,
        "prompt_tokens": len(ids),
        "generated_tokens": tokens,
        "generated_text": tok.decode(tokens, skip_special_tokens=False),
        "events": events,
        "stderr": proc.stderr.strip(),
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if args.out_json:
        args.out_json.write_text(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
