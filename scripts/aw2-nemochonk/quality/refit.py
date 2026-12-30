#!/usr/bin/env python3
"""refit.py ARTIFACT TAG: fit the Engram graft on ARTIFACT by dev NLL.

The calibration points are the existing ones: the fifteen manifests of the STQ3 fit
(nemochonk-opt/stq-graft/manifests, listed in its wave1_plan.json), which a dev trace of this
representation's raw gates is compared against. finish-graft.py's sequence otherwise: the
ungrafted dev NLL, the trace, every point on dev, the bracketed vertex where the best point is
interior, and the held-out and shuffled controls for the selected manifest. Nothing here touches
the launcher or a running server."""
import json, os, shutil, subprocess, sys
from pathlib import Path

artifact, tag = sys.argv[1], sys.argv[2]
Q = Path.home() / "nemochonk-opt/quality"
G = Path.home() / "nemochonk-opt/stq-graft"
runs, manifests = Q / "runs", Q / "manifests"
env = dict(os.environ, NINFER_NANO_ONE_BANK="1")
shutil.copy(G / "manifests/trace_true.json", manifests / "trace.json")


def ppl(name, corpus, manifest=None, extra=None):
    # The perplexity tool refuses a non-empty output directory, so each run starts from none and
    # its report is the one this process just produced.
    report = runs / f"{corpus}_{name}"
    shutil.rmtree(report, ignore_errors=True)
    (runs / f"{corpus}_{name}.log").unlink(missing_ok=True)
    cmd = ["bash", str(Q / "pplq.sh"), name, corpus, artifact] + ([manifest] if manifest else [])
    out = subprocess.run(cmd, env=dict(env, **(extra or {})), capture_output=True, text=True)
    print(out.stdout.strip(), flush=True)
    return json.loads((report / "report.json").read_text())["overall"]["mean_nll"]


base = ppl("base", "dev")
trace = runs / f"trace_{tag}.txt"
ppl("trace", "dev", "trace", {"NINFER_ENGRAM_TRACE": str(trace),
                              "NINFER_ENGRAM_TRACE_H": str(runs / f"trace_{tag}_h.bin")})
out = subprocess.run([sys.executable, str(Q / "margins.py"), str(trace), str(G / "wave1_plan.json")],
                     capture_output=True, text=True)
(runs / f"margins_{tag}.txt").write_text(out.stdout)
print(out.stdout, flush=True)

plan = json.loads((G / "wave1_plan.json").read_text())
for row in plan:
    shutil.copy(G / f"manifests/{row['tag']}.json", manifests / f"{row['tag']}.json")
values = {row["tag"]: ppl(row["tag"], "dev", row["tag"]) for row in plan}
manifest = lambda name: json.loads((manifests / f"{name}.json").read_text())
best = min(values, key=values.get)
tau = manifest(best)["tau"][0]
points = [(0.0, base)] + sorted((manifest(t)["alpha"][0], v) for t, v in values.items()
                                if manifest(t)["tau"][0] == tau)
i = points.index((manifest(best)["alpha"][0], values[best]))
if i + 1 < len(points) and values[best] < base:
    (a, x), (b, y), (c, z) = points[i - 1:i + 2]
    left, right = (y - x) / (b - a), (z - y) / (c - b)
    if right > left:
        vertex = round((a + b - left * (c - a) / (right - left)) / 2, 6)
        if a < vertex < c and vertex != b:
            (manifests / "vertex.json").write_text(json.dumps(dict(manifest(best), alpha=[vertex, 0.0]), indent=2))
            values["vertex"] = ppl("vertex", "dev", "vertex")
            best = min(values, key=values.get)
print("dev:", {k: round(v, 6) for k, v in values.items()}, "base", round(base, 6), flush=True)
print("selected", best, manifest(best)["tau"], manifest(best)["alpha"], flush=True)
ho = {"off": ppl("ho_off", "ho"), "on": ppl("ho_on", "ho", best)}
(manifests / "shuffled.json").write_text(json.dumps(dict(manifest(best), mode="shuffled"), indent=2))
ho["shuffled"] = ppl("ho_shuffled", "ho", "shuffled")
print("held-out:", ho, flush=True)
json.dump({"artifact": artifact, "tag": tag, "dev": values, "dev_base": base, "selected": best,
           "manifest": manifest(best), "held_out": ho},
          open(Q / f"selection_{tag}.json", "w"), indent=1)
print("REFIT_DONE", best, flush=True)
