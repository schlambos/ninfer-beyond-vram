#!/usr/bin/env python3
"""Offline tests for stats_delta.py on M4 baseline snapshots and synthetic M5 intervals."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import stats_delta as sd

M4_DIR = os.environ.get("T6_M4_STATS_DIR",
                        "/mnt/sn850/hy41/evidence-m4-20261226T153823Z/champion")


class StatsDeltaTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(prefix="stats-delta-test-")
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)

    def write(self, name, doc):
        p = self.dir / name
        p.write_text(json.dumps(doc))
        return str(p)

    def run_cli(self, before, after, init=None, label="test"):
        cmd = [sys.executable, str(HERE / "stats_delta.py"), "--before", before,
               "--after", after, "--label", label, "--json", str(self.dir / "out.json")]
        if init:
            cmd += ["--init", init]
        r = subprocess.run(cmd, capture_output=True, text=True)
        return r

    def test_m4_baselines_exact_figures_and_null_unmeasured(self):
        p0 = Path(M4_DIR) / "stats-00-init.json"
        p1 = Path(M4_DIR) / "stats-01-after-cb.json"
        self.assertTrue(p0.exists() and p1.exists(), f"M4 snapshots not found in {M4_DIR}")
        before = json.loads(p0.read_text())
        after = json.loads(p1.read_text())
        iv = sd.interval(before, after, "M4 cb.py full")
        self.assertAlmostEqual(iv["derived"]["demand_h2d_GB"], 1822.600065024, places=9)
        self.assertAlmostEqual(iv["derived"]["demand_drive_GB"], 672.929040384, places=9)
        self.assertEqual(iv["counters"]["committed decode tokens"], 2313)
        self.assertEqual(iv["counters"]["decode rounds"], 903)
        self.assertIsNone(iv["derived"]["graph_device_wait_s"])
        self.assertIsNone(iv["derived"]["lookahead_gpu_h2d_GB"])
        self.assertIsNone(iv["derived"]["graph_wait_loss_free"])

        # CLI run with --init reproduces exact M4 figures too.
        r = self.run_cli(str(p0), str(p1), init=str(p0), label="M4 cb.py full")
        self.assertEqual(r.returncode, 0, r.stderr)
        doc = json.loads(Path(self.dir / "out.json").read_text())
        self.assertAlmostEqual(doc["interval"]["derived"]["demand_h2d_GB"], 1822.600065024, places=9)

        # Explicit JSON nulls on keys that M4 predates are handled without treating as 0.
        b2 = json.loads(json.dumps(before))
        a2 = json.loads(json.dumps(after))
        a2["experts"]["graph_wait"] = None
        a2["experts"]["lookahead"] = {"gpu_copied_bytes": None, "nvme_read_bytes": None}
        b2["experts"]["graph_wait"] = None
        b2["experts"]["lookahead"] = {"gpu_copied_bytes": None, "nvme_read_bytes": None}
        iv2 = sd.interval(b2, a2, "null fields")
        self.assertIsNone(iv2["derived"]["graph_device_wait_s"])
        self.assertIsNone(iv2["derived"]["lookahead_gpu_h2d_GB"])
        self.assertIsNone(iv2["derived"]["lookahead_nvme_read_GB"])
        self.assertIn("experts.graph_wait.device_ns", iv2["unmeasured_nullable"])

    def test_load_report_serializer_keys_match_stats_delta_paths(self):
        d = os.environ.get("T6_LOAD_REPORT_JSON_DIR")
        if not d:
            self.skipTest("T6_LOAD_REPORT_JSON_DIR not set")
        unme = json.loads((Path(d) / "stats-unmeasured.json").read_text())
        meas = json.loads((Path(d) / "stats-measured.json").read_text())
        zero = json.loads((Path(d) / "stats-zero-device-wait.json").read_text())
        # Unmeasured nullable paths are JSON null in serializer output and skipped by delta().
        self.assertIsNone(sd.get(unme, "experts.lookahead.gpu_copied_bytes"))
        self.assertIsNone(sd.get(unme, "experts.lookahead.nvme_read_bytes"))
        self.assertIsNone(sd.get(unme, "experts.graph_wait.device_ns"))
        iv_u = sd.interval(unme, unme, "same")
        self.assertIsNone(iv_u["derived"]["graph_device_wait_s"])
        self.assertIsNone(iv_u["derived"]["lookahead_gpu_h2d_GB"])

        # Every non-null COUNTERS path present in measured serializer output is read by get().
        found = 0
        for path in sd.COUNTERS:
            val = sd.get(meas, path)
            if val is not None:
                found += 1
                self.assertIsInstance(val, (int, float), path)
        self.assertGreaterEqual(found, 35)
        self.assertEqual(sd.get(unme, "experts.submitted_read_bytes"), 777777)
        self.assertEqual(sd.get(unme, "experts.misses"), 12345)
        # Make before differ by subtracting deltas so deltas equal known nonzero values.
        b = json.loads(json.dumps(meas))
        b["uptime_seconds"] = meas["uptime_seconds"] - 10.0 if meas["uptime_seconds"] >= 10 else 0.0
        # Simpler: use unme -> meas (unme has 0 for many experts fields; make before from meas with offsets).
        b = json.loads(json.dumps(meas))
        b["uptime_seconds"] = meas["uptime_seconds"] - 5.0
        b["experts"]["lookahead"]["gpu_copied_bytes"] -= 1_000_000_000
        b["experts"]["lookahead"]["nvme_read_bytes"] -= 500_000_000
        b["experts"]["graph_wait"]["device_ns"] -= 1_000_000_000
        iv = sd.interval(b, meas, "measured")
        self.assertEqual(iv["counters"]["lookahead GPU prefetch H2D bytes"], 1_000_000_000)
        self.assertEqual(iv["counters"]["lookahead NVMe read bytes (completed)"], 500_000_000)
        self.assertAlmostEqual(iv["derived"]["lookahead_gpu_h2d_GB"], 1.0, places=12)
        self.assertAlmostEqual(iv["derived"]["lookahead_nvme_read_GB"], 0.5, places=12)
        self.assertAlmostEqual(iv["derived"]["graph_device_wait_s"], 1.0, places=12)
        self.assertTrue(iv["derived"]["graph_wait_loss_free"])

    def test_synthetic_m5_nonzero_lookahead_bytes_and_graph_waits(self):
        b = {"model": "hy4", "uptime_seconds": 100.0,
             "counters": {"committed_decode_tokens": 100, "decode_rounds": 50},
             "experts": {
                 "transferred_bytes": 10_000_000_000, "miss_read_bytes": 5_000_000_000,
                 "bank_wait_ns": 2_000_000,
                 "lookahead": {"gpu_issued": 100, "gpu_hits": 30, "nvme_issued": 20,
                               "gpu_copied_bytes": 50_000_000, "nvme_read_bytes": 1_000_000},
                 "graph_wait": {"device_ns": 3_000_000_000, "samples": 40, "lost": 0},
             }}
        a = json.loads(json.dumps(b))
        a["uptime_seconds"] = 112.0
        a["counters"]["committed_decode_tokens"] += 2300
        a["counters"]["decode_rounds"] += 900
        a["experts"]["lookahead"]["gpu_issued"] += 500
        a["experts"]["lookahead"]["gpu_hits"] += 200
        a["experts"]["lookahead"]["nvme_issued"] += 100
        a["experts"]["lookahead"]["gpu_copied_bytes"] += 1_250_000_000
        a["experts"]["lookahead"]["nvme_read_bytes"] += 750_000_000
        a["experts"]["graph_wait"]["device_ns"] += 1_500_000_000
        a["experts"]["graph_wait"]["samples"] += 500
        a["experts"]["graph_wait"]["lost"] += 0

        bp = self.write("before.json", b)
        ap = self.write("after.json", a)
        r = self.run_cli(bp, ap, label="M5 synthetic")
        self.assertEqual(r.returncode, 0, r.stderr)
        doc = json.loads(r.stdout)["interval"]
        self.assertEqual(doc["counters"]["lookahead GPU prefetch H2D bytes"], 1_250_000_000)
        self.assertEqual(doc["counters"]["lookahead NVMe read bytes (completed)"], 750_000_000)
        self.assertEqual(doc["counters"]["graph device wait ns (device stamps)"], 1_500_000_000)
        self.assertAlmostEqual(doc["derived"]["lookahead_gpu_h2d_GB"], 1.25, places=12)
        self.assertAlmostEqual(doc["derived"]["lookahead_nvme_read_GB"], 0.75, places=12)
        self.assertAlmostEqual(doc["derived"]["graph_device_wait_s"], 1.5, places=12)
        self.assertEqual(doc["derived"]["lookahead_gpu_bytes_per_issued"], 2_500_000)
        self.assertAlmostEqual(doc["derived"]["lookahead_nvme_bytes_per_issued"], 7_500_000, places=6)
        self.assertTrue(doc["derived"]["graph_wait_loss_free"])
        self.assertTrue(all(c["ok"] for c in doc["checks"]))

        # Negative coherence check: issued 0 with positive bytes fails cross-check & exit code 1.
        bad_a = json.loads(json.dumps(a))
        bad_a["experts"]["lookahead"]["gpu_issued"] = b["experts"]["lookahead"]["gpu_issued"]
        bap = self.write("bad-after.json", bad_a)
        rb = self.run_cli(bp, bap, label="bad")
        self.assertEqual(rb.returncode, 1)
        self.assertIn("lookahead GPU bytes", rb.stderr)

        # graph_wait loss flag surfaces nonzero lost stamps without crashing.
        a_loss = json.loads(json.dumps(a))
        a_loss["experts"]["graph_wait"]["lost"] = 7
        lp = self.write("loss-after.json", a_loss)
        rl = self.run_cli(bp, lp, label="loss")
        self.assertEqual(rl.returncode, 0, rl.stderr)
        self.assertFalse(json.loads(rl.stdout)["interval"]["derived"]["graph_wait_loss_free"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
