#!/usr/bin/env python3
"""margins.py TRACE [PLAN.json]: the rows a tau keeps and their mean excess over tau, from a dev
trace taken with the trace manifest (tau 0, alpha 1e-30), beside the same quantities of an
earlier plan. Prints only; the calibration grid itself is the earlier plan's manifests."""
import json, sys

gates = [float(line.split()[3]) for line in open(sys.argv[1]) if not line.startswith("#")]
plan = {round(p["tau"], 3): p for p in json.load(open(sys.argv[2]))} if len(sys.argv) > 2 else {}
print("rows", len(gates))
for tau in (0.96, 0.8, 0.65, 0.5, 0.15):
    active = [g - tau for g in gates if g > tau]
    m_act = sum(active) / max(len(active), 1)
    old = plan.get(tau)
    if old:
        print(f"tau {tau:4.2f}: n_active {len(active):5d} (plan {old['n_active']:5d})  "
              f"m_act {m_act:.6f} (plan {old['m_act']:.6f})  "
              f"alpha_full x m_act in the plan {old['alpha_full'] * old['m_act']:.5f}")
    else:
        print(f"tau {tau:4.2f}: n_active {len(active):5d}  m_act {m_act:.6f}")
