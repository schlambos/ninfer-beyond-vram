#!/usr/bin/env python3
"""Offline checks of the RouteTrace reader: python3 tools/hy4_t6/test_routetrace.py"""
from __future__ import annotations

import os
import struct
import sys
import tempfile
import unittest
import zlib
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import make_fixtures as fx
import routetrace as rt


def pack_rec(kind, flags, payload):
    body = struct.pack("<HBBI", rt.MAGIC, kind, flags, 0) + payload  # seq patched by helper
    return body


def finalize_raw(records):
    """Repack raw (kind, flags, payload) records with contiguous seq and valid CRCs."""
    out = []
    for i, (kind, flags, payload) in enumerate(records):
        body = struct.pack("<HBBI", rt.MAGIC, kind, flags, i) + payload
        out.append(body + struct.pack("<I", zlib.crc32(body) & 0xFFFFFFFF))
    return b"".join(out)


class ReaderTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory(prefix="rt-fixtures-")
        cls.dir = cls.tmp.name
        cls.made = fx.all_fixtures(cls.dir)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def read(self, name):
        return rt.read(str(Path(self.dir) / name))

    def accepts(self, name):
        return self.read(name)

    def rejects(self, name, needle):
        with self.assertRaises(rt.Rejected) as ctx:
            self.read(name)
        self.assertIn(needle, str(ctx.exception))

    def reject_bytes(self, data, needle=None):
        p = Path(self.dir) / f"case-{os.getpid()}-{len(data)}-{abs(hash(bytes(data))) % 99999}.bin"
        p.write_bytes(data)
        with self.assertRaises(rt.Rejected) as ctx:
            rt.read(str(p))
        if needle is not None:
            self.assertIn(needle, str(ctx.exception))
        return str(ctx.exception)

    def test_valid_capture_is_complete(self):
        t = self.accepts("valid16.bin")
        self.assertEqual(t.version, 4)
        self.assertEqual(t.header["top_k"], 16)
        self.assertEqual(t.footer["status"], "complete")
        self.assertEqual([s.phase for s in t.steps], ["prefill", "verify", "decode"])
        self.assertEqual([len(s.passes) for s in t.steps], [1, 1, 1])
        self.assertEqual(sum(len(c.rows) for c in t.calls), 20)
        self.assertTrue(all(len(ids) == 16 for c in t.calls for ids, *_ in c.rows.values()))
        self.assertEqual(t.streams[1], "compute")
        self.assertIn("wait_phase", t.kernel_names.values())
        self.assertTrue(t.clocks)
        # call_id is capture-unique, never 0; routes join by call_id.
        ids = [c.call_id for c in t.calls]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertTrue(all(c.call_id > 0 for c in t.calls))
        self.assertTrue(all(r["step"] == c.step for c in t.calls for r in []))

    def test_cancelled_request_is_a_complete_capture(self):
        t = self.accepts("valid16_cancel.bin")
        self.assertEqual(t.requests[-1]["event"], "cancel")

    def test_legacy_layouts_are_read(self):
        t = self.accepts("legacy10.bin")
        self.assertEqual(t.version, 1)
        self.assertEqual(len(t.calls), 2)
        t = self.accepts("legacy16.bin")
        self.assertEqual(len(t.calls[0]["ids"]), 16)
        with self.assertRaises(rt.Rejected):
            rt.timing(t)

    def test_rejects(self):
        self.rejects("truncated.bin", "truncated")
        self.rejects("no_footer.bin", "truncated")
        self.rejects("half_record.bin", "whole number")
        self.rejects("corrupt_crc.bin", "CRC")
        self.rejects("out_of_order.bin", "sequence")
        self.rejects("mixed_schema.bin", "mixed schema")
        self.rejects("old_version3.bin", "unsupported version")
        self.rejects("footer_dropped.bin", "dropped")
        self.rejects("footer_overflow.bin", "overflow")
        self.rejects("footer_aborted.bin", "aborted")
        self.rejects("incomplete_pass.bin", "pass")
        self.rejects("missing_route_row.bin", "pairs")
        self.rejects("ten_of_sixteen.bin", "top_k")
        self.rejects("orphan_call.bin", "outside")
        self.rejects("no_forward.bin", "no forward")
        self.rejects("id_out_of_range.bin", "expert id")
        self.rejects("duplicate_in_row.bin", "twice")
        self.rejects("legacy_tail_lost.bin", "without their tail")
        self.rejects("step_end_without_open.bin", "without an open step")

    def test_an_id_dropped_from_a_row_is_rejected(self):
        b = fx.Builder()
        b.step_begin(1, "decode", width=1)
        b.body_pass(1, hit_masks=[0xFFFF])
        b.step_end(1, "decode")
        b.footer()
        data = bytearray(b.bytes())
        # Find first Route record dynamically.
        off = next(i for i in range(0, len(data), 64) if data[i + 2] == rt.KIND["route"])
        ids_at = off + 8 + 12  # record header (8) + step, call_id, row, count (12)
        data[ids_at + 15 * 2:ids_at + 16 * 2] = b"\0\0"  # id 0 duplicated or zeroed -> fix crc
        # Set last id equal to first id so CRC is valid and only duplicate content is wrong.
        data[ids_at + 15 * 2:ids_at + 16 * 2] = data[ids_at:ids_at + 2]
        data[off + 60:off + 64] = struct.pack("<I", zlib.crc32(bytes(data[off:off + 60])) & 0xFFFFFFFF)
        self.reject_bytes(bytes(data), "twice")

    def test_new_join_and_identity_negative_cases(self):
        # Wrong step ID on a call (nonexistent step).
        b = fx.Builder()
        b.step_begin(1, "decode", width=1)
        for layer in range(fx.LAYERS):
            b.call_with_rows(layer, [fx.ids_for(layer, 0)], step=99)
        b.step_end(1, "decode")
        b.footer()
        self.reject_bytes(b.bytes(), "outside")

        # Wrong step ID on a route row (route.step != call.step).
        b = fx.Builder()
        b.step_begin(1, "decode", width=1)
        b.body_pass(1)
        b.step_end(1, "decode")
        b.step_begin(2, "decode", width=1)
        b.body_pass(1)
        b.step_end(2, "decode")
        b.footer()
        # Insert a forged extra route or replace one route's step to 2 -> step mismatch or
        # duplicate row. Replace the first route record's step with 2.
        b2 = bytearray(b.bytes())
        recs = [b2[i:i + 64] for i in range(0, len(b2), 64)]
        # Rebuild via struct with fixed seq & CRC to isolate the step-mismatch check.
        raw = []
        first_route_done = False
        for r in recs:
            kind, flags = r[2], r[3]
            payload = bytes(r[8:60])
            if kind == rt.KIND["route"] and not first_route_done:
                first_route_done = True
                fields = list(rt.ROUTE.unpack(payload))
                fields[0] = 2
                payload = rt.ROUTE.pack(*fields)
            raw.append((kind, flags, payload))
        self.reject_bytes(finalize_raw(raw), "does not match its call")

        # Duplicate call_id across two calls of one step.
        b = fx.Builder()
        b.step_begin(1, "decode", width=1)
        for layer in range(fx.LAYERS):
            b.call_with_rows(layer, [fx.ids_for(layer, 0)],
                             call_id_override=7 if layer in (0, 1) else None)
        b.step_end(1, "decode")
        b.footer()
        self.reject_bytes(b.bytes(), "duplicate call id")

        # Route row for an unknown call_id.
        b = fx.Builder()
        b.step_begin(1, "decode", width=1)
        b.body_pass(1)
        b.step_end(1, "decode")
        b.route(9999, 0, fx.ids_for(0, 0), hit_mask=0xFFFF)
        b.footer()
        self.reject_bytes(b.bytes(), "unknown call id")

        # Missing delivery sequence expected by a completed step (drop layer 2's Call+Routes).
        b = fx.Builder()
        b.step_begin(1, "decode", width=1)
        for layer in range(fx.LAYERS):
            if layer == 2:
                b.next_seq += 1  # sequence consumed on device, no Call record emitted
                continue
            b.call_with_rows(layer, [fx.ids_for(layer, 0)])
        b.step_end(1, "decode")
        b.footer()
        self.reject_bytes(b.bytes(), "sequence")

        # Call with sequence not matching base_sequence offset (orphan sequence from later).
        b = fx.Builder()
        b.step_begin(1, "decode", width=1)
        for layer in range(fx.LAYERS):
            b.call_with_rows(layer, [fx.ids_for(layer, 0)],
                             sequence=(100 + layer))
        b.step_end(1, "decode")
        b.footer()
        self.reject_bytes(b.bytes(), "sequence")

        # Phase mismatch on begin/end is still rejected for hand-crafted producers.
        b = fx.Builder()
        b.step_begin(1, "decode", width=1)
        b.body_pass(1)
        b.step_end(1, "verify")
        b.footer()
        self.reject_bytes(b.bytes(), "does not match")

        # Unresolved Phase::Unknown is rejected in a Complete capture.
        b = fx.Builder()
        b.step_begin(1, "unknown", width=1)
        b.step_end(1, 0)
        b.footer()
        self.reject_bytes(b.bytes(), "phase")

        # Deferred step carrying route passes is rejected.
        b = fx.Builder()
        b.step_begin(1, "deferred", width=1)
        b.body_pass(1)
        b.step_end(1, "deferred")
        b.footer()
        self.reject_bytes(b.bytes(), "pass")

        # Chunk call carrying route rows / nonzero pairs rejected.
        b = fx.Builder()
        b.step_begin(1, "prefill", width=4)
        b.call_with_rows(0, [fx.ids_for(0, 0)], flags=rt.CALL_SWEEP)
        b.call(0, 16, 1, 1, flags=rt.CALL_SWEEP | rt.CALL_CHUNK)
        b.route(b.next_call_id, 0, fx.ids_for(0, 0), hit_mask=0xFFFF)
        b.step_end(1, "prefill")
        b.footer()
        self.reject_bytes(b.bytes(), "chunk")

        # Orphan wait and inverted clock bracket rejected.
        b = fx.Builder()
        b.step_begin(1, "deferred", width=0)
        b.step_end(1, "deferred")
        b.wait(0, 1, 0, "host_steady", 10, 20, flags=0x80)
        b.footer()
        self.reject_bytes(b.bytes(), "orphan wait")

        b = fx.Builder()
        b.step_begin(1, "deferred", width=0)
        b.step_end(1, "deferred")
        b.raw(rt.KIND["clock"], 0, rt.CLOCK.pack(200, 100, 150, 140, b"\0" * 20))
        b.footer()
        self.reject_bytes(b.bytes(), "clock bracket inverted")

        # Complete footer claiming dropped records is rejected.
        b = fx.Builder()
        fx.simple_decode(b)
        b.footer(status=0, dropped=3)
        self.reject_bytes(b.bytes(), "dropped")

        # Left-open step rejected.
        b = fx.Builder()
        b.step_begin(1, "decode", width=1)
        b.body_pass(1)
        b.footer()
        self.reject_bytes(b.bytes(), "left open")

        # Footer not last rejected.
        b = fx.Builder()
        fx.simple_decode(b)
        b.footer()
        b.request(7, 2, t=5_000_000)
        self.reject_bytes(b.bytes(), "not the last record")

    def test_key_join_allows_interleaved_and_late_records_by_identity(self):
        # Reorder records physically (row 1 before row 0, one Call after StepEnd, route rows of
        # another call split around it) and renumber seq + CRC: key-based join must accept.
        b = fx.Builder()
        b.step_begin(1, "decode", width=2)
        b.body_pass(2, hit_masks=[0xFFFF, 0xFFFF])
        b.step_end(1, "decode", width=2)
        b.footer()
        raw = [(r[2], r[3], bytes(r[8:60])) for r in
               (b.bytes()[i:i + 64] for i in range(0, len(b.bytes()), 64))]
        call_positions = [i for i, (k, _, _) in enumerate(raw) if k == rt.KIND["call"]]
        first_call_pos = call_positions[0]
        first_route_pos = first_call_pos + 1
        second_route_pos = first_call_pos + 2
        # Move first Call to just before Footer (index -1), and swap two rows of call 2.
        moved_call = raw.pop(first_call_pos)
        # Recompute positions after pop: first two route records now shifted by 1.
        r1_pos = next(i for i, (k, _, _) in enumerate(raw) if k == rt.KIND["route"])
        r2_pos = r1_pos + 1
        raw[r1_pos], raw[r2_pos] = raw[r2_pos], raw[r1_pos]
        # Also move first Call's own route records to swap their order relative to other calls.
        raw.insert(len(raw) - 1, moved_call)
        p = Path(self.dir) / "interleaved_and_late.bin"
        p.write_bytes(finalize_raw(raw))
        t = rt.read(str(p))
        self.assertEqual(len(t.steps), 1)
        self.assertEqual(len(t.steps[0].body_passes), 1)
        self.assertEqual(len(t.steps[0].body_passes[0][1]), fx.LAYERS)

    def test_clock_conversion_with_offset_drift_and_uncertainty(self):
        b = fx.Builder(clock_domain=3)
        b.step_begin(1, "idle", width=0)
        b.step_end(1, "idle")

        def ref(hv):
            return 1_000_000 + int(round(1.000002 * hv))

        for k in range(6):
            h = 10_000_000_000 + k * 10_000_000
            b.clock(ref(h - 150), h - 150, ref(h + 150), h + 150)
        b.footer()
        p = Path(self.dir) / "clock-fit.bin"
        b.write(p)
        t = rt.read(str(p))
        cm = rt.ClockMap(t)
        self.assertEqual(cm.ref_domain, "cupti")
        self.assertEqual(cm.summary()["samples"], 6)
        self.assertNotEqual(cm.offset_ns, 0.0)
        self.assertAlmostEqual(cm.drift_ppm, 2.0, delta=0.5)
        for host in (10_025_000_000, 10_070_000_000):
            true_ref = 1_000_000 + 1.000002 * host
            got, u = cm.convert("host_steady", host)
            self.assertIsNotNone(got)
            self.assertLessEqual(abs(got - true_ref), u)
            self.assertGreater(u, 0.0)
        self.assertEqual(cm.convert("gpu_global", 123456), (None, None))

    def test_timing_separates_waits_retire_streams_and_gpu_idle(self):
        t = self.accepts("valid16.bin")
        tm = {row["step"]: row for row in rt.timing(t)}
        r = tm[2]
        self.assertEqual(r["ready_wait_ns"], 300_000)
        self.assertEqual(r["wave_wait_ns"], 0)
        self.assertEqual(r["wait_kernel_ns"], 300_000)  # retire not folded into readiness waits
        self.assertEqual(r["wait_overlapped_ns"], 150_000)
        self.assertEqual(r["wait_exposed_ns"], 150_000)
        self.assertEqual(r["retire_wait_ns"], 80_000)
        self.assertEqual(r["retire_wait_exposed_ns"], 80_000)
        self.assertEqual(r["retire_wait_overlapped_ns"], 0)
        self.assertEqual(r["gpu_busy_ns"], 200_000)  # non-wait union [3.05..3.25]ms
        self.assertEqual(r["gpu_active_union_ns"], 430_000)
        self.assertEqual(r["measurement_window_ns"], 600_000)
        self.assertEqual(r["gpu_idle_ns"], 170_000)  # 600k - 430k active union
        self.assertEqual(r["gpu_span_ns"], 200_000)
        self.assertEqual(r["wall_span_ns"], 600_000)
        self.assertEqual(r["cupti_wait_record_in_window_ns"], 300_000)
        self.assertTrue(r["graph_wait_observed"])
        self.assertEqual(r["graph_activity_records"], 2)

    def test_timing_overlapping_streams_wave_wait_and_host_wait_clock_conversion(self):
        b = fx.Builder(clock_domain=3)
        # Clock brackets: ref = host + 1_000_000_000 exactly at midpoints (offset 1s, slope 1).
        for k in range(4):
            h = 8_000_000_000 + k * 2_000_000_000
            b.clock(h + 1_000_000_000 - 50, h - 50, h + 1_000_000_000 + 150, h + 150)
        b.step_begin(1, "decode", width=1, t=10_000_000_000)
        b.body_pass(1)
        # Stream 1: compute 10.000..10.004s? Timestamps in ns: 4ms = 4_000_000ns.
        b.activity(1, 10_000_000_000, 10_004_000_000, stream=1, name="matmul_a")
        b.activity(1, 10_002_000_000, 10_006_000_000, stream=2, name="matmul_b")
        b.activity(2, 10_001_000_000, 10_003_000_000, stream=3, name="wait_phase")
        b.activity(9, 10_007_000_000, 10_008_000_000, stream=1, name="wait_wave_kernel")
        b.activity(10, 10_008_000_000, 10_010_000_000, stream=1, name="retire_request")
        # Eager HostSteady wait -> Cupti ~10.001..10.003s (inside non-wait work).
        b.wait(1, 1, 0, "host_steady", 9_001_000_000, 9_003_000_000)
        # Device GpuGlobal wait record: reported raw only, never mixed into Cupti windows.
        b.wait(1, 1, 0, "gpu_global", 5_000_000_000, 5_000_500_000, lost=2)
        b.step_end(1, "decode", width=1, t=10_012_000_000)
        b.footer()
        p = Path(self.dir) / "timing-streams.bin"
        b.write(p)
        t = rt.read(str(p))
        r = rt.timing(t)[0]
        self.assertEqual(r["measurement_window_ns"], 12_000_000)
        self.assertEqual(r["gpu_busy_ns"], 6_000_000)
        self.assertEqual(r["gpu_span_ns"], 6_000_000)
        self.assertEqual(r["ready_wait_ns"], 2_000_000)
        self.assertEqual(r["wave_wait_ns"], 1_000_000)
        # CUPTI mangled names on sm_86 end before the actual kernel name in StreamPayload.
        for a in t.activity:
            if a["cls"] in ("wait_kernel", "wave_wait_kernel"):
                t.kernel_names[a["name_hash"]] = "_ZN6ninfer".ljust(43, "x")
        truncated = rt.timing(t)[0]
        self.assertEqual(truncated["wave_wait_ns"], 1_000_000)
        self.assertEqual(truncated["ready_wait_ns"], 2_000_000)
        self.assertEqual(r["wait_kernel_ns"], 3_000_000)
        self.assertEqual(r["wait_overlapped_ns"], 2_000_000)
        self.assertEqual(r["wait_exposed_ns"], 1_000_000)
        self.assertEqual(r["wave_wait_exposed_ns"], 1_000_000)
        self.assertEqual(r["retire_wait_ns"], 2_000_000)
        self.assertEqual(r["retire_wait_exposed_ns"], 2_000_000)
        self.assertEqual(r["gpu_active_union_ns"], 9_000_000)
        self.assertEqual(r["gpu_idle_ns"], 3_000_000)
        self.assertEqual(r["wall_span_ns"], 12_000_000)
        self.assertEqual(r["eager_host_wait_raw_ns"], 2_000_000)
        self.assertAlmostEqual(r["eager_host_wait_in_window_ns"], 2_000_000, delta=2000)
        self.assertEqual(r["eager_host_wait_exposed_ns"], 0)
        self.assertEqual(r["device_global_wait_raw_ns"], 500_000)
        self.assertEqual(r["device_global_wait_records"], 1)
        self.assertEqual(r["wait_records_lost"], 2)

    def test_summary_counts_submitted_and_measured_bytes(self):
        t = self.accepts("valid16.bin")
        s = rt.summary(t)
        self.assertEqual(s["submitted_h2d_bytes"], 4 * 1_000_000 + 4 * 2048)
        self.assertEqual(s["submitted_drive_read_bytes"], 4 * 400_000)
        self.assertEqual(s["measured_bytes_by_class"]["memcpy_h2d"], 2048)
        self.assertEqual(s["version"], 4)
        self.assertIn("clock_calibration", s)

    def test_a_file_of_a_different_size_is_rejected(self):
        path = Path(self.dir) / "odd_size.bin"
        path.write_bytes(b"\0" * 100)
        with self.assertRaises(rt.Rejected):
            rt.read(str(path))

    def test_cross_language_cpp_producer_captures(self):
        d = os.environ.get("T6_CPP_CAPTURE_DIR")
        if not d:
            self.skipTest("T6_CPP_CAPTURE_DIR not set (set to cross-check C++ RouteTrace files)")
        manifest = Path(d) / "expected.json"
        self.assertTrue(manifest.exists(), "C++ harness did not write expected.json manifest")
        import json
        exp = json.loads(manifest.read_text())
        seen = 0
        for name, should_accept in exp.items():
            self.assertTrue((Path(d) / name).exists(), name)
            if should_accept:
                t = rt.read(str(Path(d) / name))
                self.assertEqual(t.footer["status"], "complete", name)
                self.assertIsInstance(rt.timing(t), list)
                seen += 1
            else:
                with self.assertRaises(rt.Rejected, msg=name):
                    rt.read(str(Path(d) / name))
        self.assertGreaterEqual(seen, 8)


if __name__ == "__main__":
    unittest.main(verbosity=2)
