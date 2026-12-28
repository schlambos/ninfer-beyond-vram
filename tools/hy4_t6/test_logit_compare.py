#!/usr/bin/env python3
"""Offline checks of the logit comparison: python3 tools/hy4_t6/test_logit_compare.py"""
from __future__ import annotations

import json
import math
import struct
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import logit_compare as lc

VOCAB = 64


def write_nlg(path, rows):
    """rows: list of (meta dict, float32 logits)."""
    with open(path, "wb") as f:
        f.write(lc.HEADER.pack(lc.MAGIC, len(rows), VOCAB, 0, 0))
        for meta, logits in rows:
            f.write(lc.ROW.pack(meta["request"], meta["position"], meta["width"], meta["column"],
                                meta.get("fed", 0), meta.get("next", -1), meta["history"]))
            f.write(np.asarray(logits, dtype="<f4").tobytes())
    return path


def base_logits(seed, position):
    rng = np.random.default_rng(seed + position)
    return rng.normal(0.0, 2.0, VOCAB).astype(np.float32)


class FullTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(prefix="logit-")
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)

    def rows(self, mutate=None):
        out = []
        for pos in range(4):
            logits = base_logits(7, pos)
            if mutate:
                logits = mutate(pos, logits)
            out.append(({"request": 1, "position": pos, "width": 1, "column": 0, "fed": pos,
                         "next": (pos + 1) % VOCAB, "history": 0xABC0 + pos}, logits))
        return out

    def test_identical_captures_are_exact(self):
        rows = self.rows()
        a = write_nlg(self.dir / "a.nlg", rows)
        b = write_nlg(self.dir / "b.nlg", rows)
        out = lc.compare_full(str(a), str(b))
        self.assertTrue(out["exact"])
        self.assertEqual(out["bit_identical_rows"], 4)
        self.assertLess(out["summary"]["kld"]["max"], 1e-12)
        self.assertEqual(out["summary"]["top1_agreement"], 1.0)
        self.assertIsNone(out["first_difference"])

    def test_a_perturbation_is_reported_with_its_margin(self):
        def near_tie(pos, logits):
            if pos != 2:
                return logits
            out = np.zeros_like(logits)  # a row whose only contenders are ids 3 and 5
            out[3] = np.float32(1.0)
            out[5] = np.float32(1.0 - 1e-4)
            return out

        def flipped(pos, logits):
            out = near_tie(pos, logits)
            if pos == 2:
                out[3] = np.float32(1.0 - 2e-4)
                out[5] = np.float32(1.0)
            return out
        a = write_nlg(self.dir / "a.nlg", self.rows(near_tie))
        b = write_nlg(self.dir / "b.nlg", self.rows(flipped))
        out = lc.compare_full(str(a), str(b))
        self.assertFalse(out["exact"])
        self.assertEqual(out["bit_identical_rows"], 3)
        first = out["first_difference"]
        self.assertEqual(first["position"], 2)
        self.assertNotEqual(first["reference_argmax"], first["candidate_argmax"])
        self.assertAlmostEqual(first["reference_margin"], 1e-4, places=6)
        self.assertAlmostEqual(first["candidate_margin"], 2e-4, places=6)
        self.assertGreater(out["summary"]["kld"]["max"], 0.0)
        self.assertEqual(out["summary"]["top1_agreement"], 0.75)

    def test_kl_matches_a_direct_computation(self):
        rng = np.random.default_rng(3)
        ref = rng.normal(size=VOCAB).astype(np.float32)
        cand = (ref + rng.normal(scale=0.1, size=VOCAB)).astype(np.float32)
        kl, lse_p, lse_q = lc.kl_full(ref, cand)
        p = np.exp(ref.astype(np.float64) - lse_p)
        q = np.exp(cand.astype(np.float64) - lse_q)
        direct = float(np.sum(p * (np.log(p) - np.log(q))))
        self.assertAlmostEqual(kl, direct, places=12)

    def test_a_different_history_is_refused(self):
        rows = self.rows()
        other = [({**m, "history": m["history"] + 1}, l) for m, l in rows]
        a = write_nlg(self.dir / "a.nlg", rows)
        b = write_nlg(self.dir / "b.nlg", other)
        with self.assertRaises(SystemExit) as ctx:
            lc.compare_full(str(a), str(b))
        self.assertIn("history", str(ctx.exception))

    def test_a_different_width_is_refused(self):
        rows = self.rows()
        other = [({**m, "width": 2}, l) for m, l in rows]
        a = write_nlg(self.dir / "a.nlg", rows)
        b = write_nlg(self.dir / "b.nlg", other)
        with self.assertRaises(SystemExit) as ctx:
            lc.compare_full(str(a), str(b))
        self.assertIn("width", str(ctx.exception))

    def test_cross_width_decode_vs_verify_allowed_explicitly(self):
        rows = self.rows()
        verify_rows = []
        # Simulate width-4 verify: 4 rows per window with columns 0..3 at different positions.
        w = 4
        for pos in range(4):
            meta = {"request": 1, "position": pos, "width": w, "column": pos % w,
                    "fed": pos, "next": (pos + 1) % VOCAB, "history": 0xABC0 + pos}
            verify_rows.append((meta, base_logits(7, pos)))
        # Make widths/columns actually differ from decode rows (decode width=1 col=0).
        verify_rows[1] = ({**verify_rows[1][0], "width": 4, "column": 1}, verify_rows[1][1])
        a = write_nlg(self.dir / "dec.nlg", rows)
        b = write_nlg(self.dir / "ver.nlg", verify_rows)
        # row 1 of decode has width 1 column 0, row 1 of verify has width 4 column 1: allowed.
        out = lc.compare_full(str(a), str(b), allow_width_diff=True)
        self.assertTrue(out["exact"])
        with self.assertRaises(SystemExit):
            lc.compare_full(str(a), str(b))

    def test_missing_file_is_a_clean_systemexit(self):
        with self.assertRaises(SystemExit) as ctx:
            lc.compare_full(str(self.dir / "missing-a.nlg"), str(self.dir / "missing-b.nlg"))
        self.assertIn("cannot open logit capture", str(ctx.exception))

    def test_a_cut_short_capture_is_refused(self):
        rows = self.rows()
        a = write_nlg(self.dir / "a.nlg", rows)
        data = a.read_bytes()
        (self.dir / "short.nlg").write_bytes(data[:-8])
        with self.assertRaises(SystemExit) as ctx:
            list(lc.read_nlg(str(self.dir / "short.nlg")))
        self.assertIn("cut short", str(ctx.exception))


class SparseTest(unittest.TestCase):
    def setUp(self):
        self.dir = Path(tempfile.mkdtemp(prefix="logit-sparse-"))

    def write(self, name, rows):
        path = self.dir / name
        with open(path, "w") as f:
            for row in rows:
                f.write(json.dumps(row) + "\n")
        return path

    def row(self, position, top, tail_logprob=-12.0, history=0x10):
        entries = [{"id": i, "logprob": lp} for i, lp in top]
        return {"position": position, "history": history + position, "top": entries}

    def test_identical_sparse_rows_are_zero(self):
        top = [(3, -0.2), (5, -2.0), (9, -3.5)]  # a distribution: its head holds 0.984
        rows = [self.row(p, top) for p in range(3)]
        a, b = self.write("a.jsonl", rows), self.write("b.jsonl", rows)
        out = lc.compare_sparse(str(a), str(b), 20)
        self.assertAlmostEqual(out["summary"]["kld"]["max"], 0.0, places=9)
        self.assertEqual(out["summary"]["top1_agreement"], 1.0)
        self.assertIsNone(out["exact"])
        self.assertIn("coarsened", out["kind"])

    def test_a_flip_is_located_with_its_margin(self):
        ref_top = [(3, -0.2), (5, -2.0), (9, -3.5)]
        cand_top = [(5, -0.15), (3, -0.3), (9, -3.5)]
        a = self.write("a.jsonl", [self.row(0, ref_top), self.row(1, ref_top)])
        b = self.write("b.jsonl", [self.row(0, ref_top), self.row(1, cand_top)])
        out = lc.compare_sparse(str(a), str(b), 20)
        first = out["first_difference"]
        self.assertEqual(first["position"], 1)
        self.assertEqual(first["reference_argmax"], 3)
        self.assertEqual(first["candidate_argmax"], 5)
        self.assertAlmostEqual(first["reference_margin"], 1.8, places=6)
        self.assertAlmostEqual(first["candidate_margin"], 0.15, places=6)


if __name__ == "__main__":
    unittest.main(verbosity=2)
