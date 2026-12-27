#!/usr/bin/env python3
"""What the Milestone 4 prefix-reuse rules say about prompts that share a prefix.

A model of the decision order in src/runtime/engine/hy4_flash_core.cpp (M4), written so the
reading can be checked against a live server: probes.py sends the same prompts and records the
cached tokens the server reports. Constants are the M4 source's; the reply length and the prompt
step are parameters because they come from the run.

  kMinStoredTokens 1024        a private endpoint image is stored only at or above it
  MessageCheckpoint           kGrain 256, kSlack 512, kLong 768, kSeparation 64; the frontier
                              then moves down to a prompt step end (on_steps)
  rewind                      reach = min(swa_ring - window - drafts, tail_ring - kpool - drafts);
                              the target must not lie below the floor, the end of the last prefill
  departure image             placed at departs rounded down to 256, kept for the next request

Usage:
  prefix_eligibility.py --first 517 --second 517 --shared 505 --reply 24 --shape single
  prefix_eligibility.py --first 25 --second 56 --shared 25 --reply 14 --shape two-turn
  prefix_eligibility.py --first 2000 --second 2000 --shared 1990 --reply 24 --shape single --third
"""
from __future__ import annotations

import argparse
import json

K_MIN_STORED = 1024
GRAIN, SLACK, LONG, SEPARATION = 256, 512, 768, 64
SLIDING_WINDOW = 512
KPOOL = 4
DRAFTS = 7


def rewind_reach(prefill_chunk, drafts=DRAFTS):
    swa_ring = SLIDING_WINDOW + max(prefill_chunk, drafts + 16)
    tail_ring = max(32, KPOOL * 4)
    return (min(max(0, swa_ring - SLIDING_WINDOW - drafts), max(0, tail_ring - KPOOL - drafts)),
            max(0, swa_ring - SLIDING_WINDOW - drafts), max(0, tail_ring - KPOOL - drafts))


def image_pays(tokens):
    # kImageCopyBytesPerSecond 12e9, kPrefillSecondsPerToken 2e-4, and an image that holds the
    # sliding rings whatever its length (about 53 MiB in F16).
    return tokens * 2e-4 > 2.0 * (53 * 1024 * 1024) / 12e9


def message_checkpoint(prompt_tokens, last_message_tokens, step):
    """MessageCheckpoint::at, then on_steps with the prompt step."""
    if last_message_tokens < LONG:
        return 0, "the last message is under kLong (768) tokens"
    frontier = (prompt_tokens - SLACK) // GRAIN * GRAIN
    if frontier < SEPARATION or frontier >= prompt_tokens:
        return 0, "no frontier inside the prompt"
    last_end = (frontier // step) * step if step else 0
    if last_end < SEPARATION:
        return 0, (f"the frontier {frontier} lies inside the first prompt step of {step} tokens, "
                   "so on_steps moves it to no step end")
    return last_end, f"a message checkpoint at {last_end} tokens"


def predict(first, second, shared, reply, shape, step, third=False):
    reach, swa_slack, tail_slack = rewind_reach(256)
    held = first + reply           # what the sequence holds after the first request
    floor = first                  # rewind_floors: the end of the last prefill
    out = {"shape": shape, "first_prompt_tokens": first, "reply_tokens": reply,
           "held_tokens": held, "second_prompt_tokens": second, "shared_prefix_tokens": shared,
           "rewind_reach": reach, "swa_slack": swa_slack, "tail_slack": tail_slack,
           "rewind_floor": floor, "prompt_step": step, "decisions": []}

    live = held if (held <= second - 1 and shared >= held) else 0
    out["decisions"].append({"path": "live prefix: everything the sequence holds is a prefix of "
                                     "the prompt", "reused_tokens": live,
                             "applies": live > 0,
                             "why": f"the sequence holds {held} tokens, the prompts share {shared}"})

    anchored = 0
    if shape == "two-turn" and shared >= first:
        anchored = first
    out["decisions"].append({"path": "anchored snapshot: the first prompt's end is a prefix of "
                                     "the prompt", "reused_tokens": anchored, "applies": anchored > 0,
                             "why": f"the anchor holds {first} tokens, the prompts share {shared}"})

    need = held - shared
    rewind = shared if (need > 0 and need <= reach and shared >= floor) else 0
    out["decisions"].append({"path": "rewind to the shared prefix", "reused_tokens": rewind,
                             "applies": rewind > 0,
                             "why": f"it needs {need} tokens (reach {reach}) and a target at "
                                    f"{shared} (floor {floor})"})

    store, why = 0, ""
    if shape == "system":
        boundary = first - 20
        if image_pays(boundary):
            store, why = boundary, (f"a structural boundary (the system message) at {boundary} "
                                    "tokens, and its image pays")
        else:
            why = "the system message's image does not pay for its copy"
    else:
        cp, cp_why = message_checkpoint(first, first if shape == "single" else 0, step)
        if cp >= K_MIN_STORED and image_pays(cp) and cp <= shared:
            store, why = cp, cp_why
        elif first >= K_MIN_STORED and shared >= first:
            store, why = first, f"a private endpoint image of {first} tokens"
        else:
            why = (f"{cp_why}; and a private endpoint image needs {K_MIN_STORED} tokens with the "
                   f"whole first prompt inside the second")
    if store:
        store = min(store, shared)
    out["decisions"].append({"path": "stored image", "reused_tokens": store, "applies": store > 0,
                             "why": why})

    if third:
        # The image a diverging second request leaves for the third: the departure, on the 256
        # grain, kept only when it is at or above kMinStoredTokens, below the anchor, and pays.
        at = shared // GRAIN * GRAIN
        keeps = at > 0 and at >= K_MIN_STORED and at < first and image_pays(at)
        out["third_request"] = {
            "departure_image_tokens": at if keeps else 0,
            "why": (f"the second request departs at {shared} tokens; the image lies at {at}"
                    + ("" if keeps else " and is not kept (under 1024, not below the anchor, or "
                                         "its copy does not pay)"))}

    best = max(out["decisions"], key=lambda d: d["reused_tokens"])
    out["predicted_reused_tokens"] = best["reused_tokens"]
    out["predicted_path"] = best["path"]
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--first", type=int, required=True, help="prompt 1 tokens")
    ap.add_argument("--second", type=int, required=True, help="prompt 2 tokens")
    ap.add_argument("--shared", type=int, required=True, help="common prefix tokens")
    ap.add_argument("--reply", type=int, default=24, help="tokens the first request generated")
    ap.add_argument("--shape", choices=["single", "system", "two-turn"], default="single")
    ap.add_argument("--step", type=int, default=10240, help="prompt step (sweep max) tokens")
    ap.add_argument("--third", action="store_true", help="also predict the third request")
    a = ap.parse_args()
    print(json.dumps(predict(a.first, a.second, a.shared, a.reply, a.shape, a.step, a.third),
                     indent=1, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
