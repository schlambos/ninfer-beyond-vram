#!/usr/bin/env python3
"""Cross-check C++ RouteTrace outputs against tools/hy4_t6/routetrace.py (strict reader + timing).

Usage: verify_cross_language.py CAPTURE_DIR
CAPTURE_DIR must contain expected.json ({filename: bool}) written by test_route_trace_calls.
Returns exit 0 iff every file's accept/reject matches expected.json and timing() succeeds on all
accepted traces. Also runs `routetrace.py check` and `routetrace.py timing` CLI subprocesses on
every file to verify the CLI entry points themselves.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
TOOLS = Path(os.environ.get("T6_TOOLS_DIR", str(HERE)))
sys.path.insert(0, str(TOOLS))
sys.path.insert(1, str(HERE))

import routetrace as rt  # noqa: E402


def main() -> int:
    d = Path(sys.argv[1])
    exp = json.loads((d / "expected.json").read_text())
    ok = fail = accepted_count = 0
    for name, should_accept in sorted(exp.items()):
        p = d / name
        cli = subprocess.run([sys.executable, str(TOOLS / "routetrace.py"), "check", str(p)],
                             capture_output=True, text=True)
        try:
            t = rt.read(str(p))
            accepted = True
            reason = f"ACCEPTED ({t.records} records, {len(t.steps)} steps)"
            tm = rt.timing(t)
            assert len(tm) == len(t.steps)
            tcli = subprocess.run([sys.executable, str(TOOLS / "routetrace.py"), "timing", str(p)],
                                  capture_output=True, text=True)
            if tcli.returncode != 0:
                raise AssertionError(f"timing CLI failed on {name}: {tcli.stderr}")
        except rt.Rejected as e:
            accepted = False
            reason = f"REJECTED ({e})"
        match = (accepted == should_accept) and ((cli.returncode == 0) == should_accept)
        if match:
            ok += 1
            if accepted:
                accepted_count += 1
            print(f"[OK] {name}: {reason}")
        else:
            fail += 1
            print(f"[MISMATCH] {name}: expected accept={should_accept}, got {reason}, "
                  f"cli rc={cli.returncode}, cli out={cli.stdout.strip()}")
    print(f"cross-language summary: {ok} matched expectations, {fail} mismatches, "
          f"{accepted_count} accepted captures with timing() verified")
    return 0 if fail == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
