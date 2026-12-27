#!/usr/bin/env python3
"""Offline checks of the RouteTrace reader: python3 tools/hy4_t6/test_routetrace.py"""
from __future__ import annotations

import struct
import sys
import tempfile
import unittest
import zlib
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import make_fixtures as fx
import routetrace as rt


class ReaderTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dir = tempfile.mkdtemp(prefix="rt-fixtures-")
        cls.made = fx.all_fixtures(cls.dir)

    def read(self, name):
        return rt.read(str(Path(self.dir) / name))

    def accepts(self, name):
        return self.read(name)

    def rejects(self, name, needle):
        with self.assertRaises(rt.Rejected) as ctx:
            self.read(name)
        self.assertIn(needle, str(ctx.exception))

    def test_valid_capture_is_complete(self):
        t = self.accepts("valid16.bin")
        self.assertEqual(t.version, 3)
        self.assertEqual(t.header["top_k"], 16)
        self.assertEqual(t.footer["status"], "complete")
        self.assertEqual([s.phase for s in t.steps], ["prefill", "verify", "decode"])
        self.assertEqual([len(s.passes) for s in t.steps], [1, 1, 1])
        self.assertEqual(sum(len(c.rows) for c in t.calls), 20)
        # All 16 ids of every row, in router order.
        self.assertTrue(all(len(ids) == 16 for c in t.calls for ids, *_ in c.rows.values()))
        self.assertEqual(t.streams[1], "compute")
        self.assertIn("wait_phase", t.kernel_names.values())

    def test_cancelled_request_is_a_complete_capture(self):
        t = self.accepts("valid16_cancel.bin")
        self.assertEqual(t.requests[-1]["event"], "cancel")

    def test_legacy_layouts_are_read(self):
        t = self.accepts("legacy10.bin")
        self.assertEqual(t.version, 1)
        self.assertEqual(len(t.calls), 2)
        t = self.accepts("legacy16.bin")
        self.assertEqual(len(t.calls[0]["ids"]), 16)

    def test_rejects(self):
        self.rejects("truncated.bin", "truncated")
        self.rejects("no_footer.bin", "truncated")
        self.rejects("corrupt_crc.bin", "CRC")
        self.rejects("out_of_order.bin", "sequence")
        self.rejects("mixed_schema.bin", "mixed schema")
        self.rejects("footer_dropped.bin", "dropped")
        self.rejects("footer_overflow.bin", "overflow")
        self.rejects("footer_aborted.bin", "aborted")
        self.rejects("incomplete_pass.bin", "pass")
        self.rejects("ten_of_sixteen.bin", "top_k")
        self.rejects("orphan_call.bin", "outside")
        self.rejects("no_forward.bin", "no forward")
        self.rejects("id_out_of_range.bin", "expert id")
        self.rejects("duplicate_in_row.bin", "twice")
        self.rejects("legacy_tail_lost.bin", "without their tail")

    def test_an_id_dropped_from_a_row_is_rejected(self):
        # 15 of 16 ids with the row's count still 16: the CRC and sequence are valid, the row is not.
        b = fx.Builder()
        b.step_begin(1, 4, width=1)
        for layer in range(fx.LAYERS):
            b.call_with_rows(1, layer + 1, layer, [fx.ids_for(layer, 0)], hit_masks=[0xFFFF])
        b.step_end(1, 4, width=1, calls=fx.LAYERS)
        b.footer()
        data = bytearray(b.bytes())
        # Record 3 is the first route (0 header, 1 step begin, 2 call, 3 route): clear its last
        # id and fix the CRC, so only the row's content is wrong.
        off = 3 * rt.RECORD
        ids_at = off + 8 + 12  # record header (8) + step, call, row, count (12)
        data[ids_at + 15 * 2:ids_at + 16 * 2] = b"\0\0"
        data[off + 60:off + 64] = struct.pack("<I", zlib.crc32(bytes(data[off:off + 60])) & 0xFFFFFFFF)
        path = Path(self.dir) / "fifteen_of_sixteen.bin"
        path.write_bytes(bytes(data))
        with self.assertRaises(rt.Rejected) as ctx:
            rt.read(str(path))
        self.assertIn("twice", str(ctx.exception))

    def test_timing_separates_exposed_from_overlapped_wait(self):
        t = self.accepts("valid16.bin")
        tm = {row["step"]: row for row in rt.timing(t)}
        self.assertEqual(tm[2]["wait_kernel_ns"], 300_000)
        self.assertEqual(tm[2]["wait_overlapped_ns"], 150_000)
        self.assertEqual(tm[2]["wait_exposed_ns"], 150_000)
        self.assertEqual(tm[2]["gpu_busy_ns"], 350_000)
        self.assertEqual(tm[2]["gpu_idle_ns"], 250_000)

    def test_summary_counts_submitted_and_measured_bytes(self):
        t = self.accepts("valid16.bin")
        s = rt.summary(t)
        self.assertEqual(s["submitted_h2d_bytes"], 4 * 1_000_000 + 4 * 2048)
        self.assertEqual(s["submitted_drive_read_bytes"], 4 * 400_000)
        self.assertEqual(s["measured_bytes_by_class"]["memcpy_h2d"], 2048)

    def test_a_file_of_a_different_size_is_rejected(self):
        path = Path(self.dir) / "odd_size.bin"
        path.write_bytes(b"\0" * 100)
        with self.assertRaises(rt.Rejected):
            rt.read(str(path))


if __name__ == "__main__":
    unittest.main(verbosity=2)
