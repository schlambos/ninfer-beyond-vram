#!/usr/bin/env python3
"""check_fresh.py FRESH_DIR: the fresh evaluation texts and questions must not repeat the
calibration, probe or evaluation material already on AW2. Prints the shared 60-character windows
of each fresh text with the earlier corpora and any repeated question; then writes the corpus
manifest the perplexity tool reads."""
import glob, json, os, re, sys

fresh = sys.argv[1]
root = os.path.expanduser("~/nemochonk-opt")
W = 60


def windows(text):
    text = " ".join(text.split())
    return {text[i:i + W] for i in range(0, max(len(text) - W, 0))}


old = set()
old_files = sorted(glob.glob(root + "/unbound-calib-20261228/corpus_*/*/*/*.txt")) + [
    root + "/stq-sim/mxfp4_answers.json", root + "/stq-sim/own_answers.json"]
for path in old_files:
    text = open(path, encoding="utf-8").read()
    if path.endswith(".json"):
        text = "\n".join(json.loads(text).values())
    old |= windows(text)
print("earlier material:", len(old_files), "files,", len(old), "windows")

streams = []
for path in sorted(glob.glob(fresh + "/data/*/*.txt")):
    name = os.path.relpath(path, fresh + "/data")
    shared = windows(open(path, encoding="utf-8").read()) & old
    print(f"{name:24s} shared windows {len(shared)}")
    if shared:
        print("   ", sorted(shared)[:2])
    streams.append({"id": name.replace("/", "-").removesuffix(".txt"), "domain": name.split("/")[0],
                    "path": "data/" + name})

norm = lambda s: re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()
old_q = {norm(json.loads(l)["question"]) for l in open(os.path.expanduser("~/engram-donor/eval_set.jsonl"))}
new_q = [json.loads(l) for l in open(fresh + "/fresh_questions.jsonl")]
print("questions:", len(new_q), "repeated:", sorted({q["id"] for q in new_q if norm(q["question"]) in old_q}))
print("answers also in the earlier set:", sorted({q["answer"] for q in new_q
                                                if norm(q["answer"]) in {norm(a) for a in
                                                   (json.loads(l)["answer"] for l in open(os.path.expanduser("~/engram-donor/eval_set.jsonl")))}}))

ids = [s["id"] for s in streams]
json.dump({"corpus_id": "aw2-quality-fresh-10x5k", "streams": streams,
           "modes": {"quick": ids, "full": ids}}, open(fresh + "/manifest.json", "w"), indent=1)
print("manifest streams:", len(streams))
