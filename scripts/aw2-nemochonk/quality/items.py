#!/usr/bin/env python3
"""items.py A.json [B.json]: the knowledge items a run did not pass, and with a second run the
items whose grading differs between the two."""
import json, sys

a = json.load(open(sys.argv[1]))
b = json.load(open(sys.argv[2])) if len(sys.argv) > 2 else None


def show(r):
    print("{} {:8s} prefix={} contains={} | {} | answer: {} | output: {!r}".format(
        r["id"], r["domain"], int(r["prefix"]), int(r["contains"]), r["question"], r["answer"],
        r["output"][:110]))


print("summary", a["summary"]["prefix_em"], "/", a["summary"]["n"], "prefix;",
      a["summary"]["contains_em"], "contains")
if b is None:
    for r in a["items"]:
        if not r["prefix"] or not r["contains"]:
            show(r)
else:
    print("summary B", b["summary"]["prefix_em"], "/", b["summary"]["n"], "prefix;",
          b["summary"]["contains_em"], "contains")
    other = {r["id"]: r for r in b["items"]}
    for r in a["items"]:
        o = other.get(r["id"])
        if o and (o["prefix"] != r["prefix"] or o["contains"] != r["contains"]):
            print("--- differs")
            show(r)
            show(o)
