#!/usr/bin/env python3
"""Synthetic RouteTrace files: valid V3 (schema revision 4) captures and corrupt ones.

The builder mirrors core/route_trace_format.h. tools/hy4_t6/test_routetrace.py reads every file
with routetrace.py and checks that the valid ones are accepted and each invalid one is rejected
for its own reason. Legacy V1/V2 fixtures are unchanged.
"""
from __future__ import annotations

import struct
import zlib
from pathlib import Path

from routetrace import (ACTIVITY_S, CALL, CALL_CHUNK, CALL_CPU, CALL_SWEEP, CALL_WIDE, CLOCK,
                        FOOTER, HDR, KERNEL_NAME_STREAM, KIND, MAGIC, PHASE_ID, RECORD,
                        REQUEST_EVENT, REQUEST_S, ROUTE, STATUS, STEP_BEGIN, STEP_END, STREAM,
                        WAIT, fnv1a32)

TOP_K = 16
LAYERS = 4
EXPERTS = 512


class Builder:
    def __init__(self, top_k=TOP_K, layers=LAYERS, experts=EXPERTS, cupti=True, limit=1 << 30,
                 clock_domain=3, version=4):
        self.top_k, self.layers, self.experts = top_k, layers, experts
        self.cupti, self.limit = cupti, limit
        self.records = []
        self.steps = 0
        self.routes = 0
        self.next_call_id = 0
        self.next_seq = 1
        self.open_step = None
        self.step_meta = {}
        self.calls_by_id = {}
        self.header(version=version, clock_domain=clock_domain)

    def raw(self, kind, flags, payload, seq=None, crc=True):
        seq = len(self.records) if seq is None else seq
        head = struct.pack("<HBBI", MAGIC, kind, flags, seq)
        body = head + payload
        tail = struct.pack("<I", zlib.crc32(body) & 0xFFFFFFFF) if crc else struct.pack("<I", 0)
        self.records.append(body + tail)
        return seq

    def header(self, version=4, clock_domain=3):
        self.raw(KIND["header"], 0, HDR.pack(version, RECORD, self.top_k, self.layers, self.experts,
                                             clock_domain, 1 if self.cupti else 0, 1_000_000,
                                             self.limit, 4242, b"\0" * 16))

    def _pid(self, phase):
        if isinstance(phase, str):
            return PHASE_ID[phase]
        return phase

    def step_begin(self, step, phase, rows=1, width=0, request=7, t=2_000_000, base_seq=None,
                   flags=0):
        self.steps += 1
        base = (self.next_seq - 1) if base_seq is None else base_seq
        self.step_meta[step] = {
            "phase": self._pid(phase), "rows": rows, "base_seq": base, "t_begin": t, "request": request,
            "body_ordinals": 0, "last_sweep_layer": -1, "sweep_pass_count": 0, "cur_sweep_pass": 0,
            "calls": 0, "width_sum": 0, "pass_widths": {},
        }
        self.open_step = step
        self.raw(KIND["step_begin"], flags,
                 STEP_BEGIN.pack(step, self._pid(phase), rows, width, request, t, base, b"\0" * 24))

    def step_end(self, step=None, phase=None, rows=None, width=None, t=3_000_000, flag=0, **counts):
        st = self.open_step if step is None else step
        m = self.step_meta[st]
        self.open_step = None
        pid = m["phase"] if phase is None else self._pid(phase)
        r = m["rows"] if rows is None else rows
        w = sum(m["pass_widths"].values()) if width is None else width
        c = {"proposed": 0, "accepted": 0, "committed": 0, "emitted": 0, "reasoning": 0,
             "visible": 0, "control": 0}
        c.update(counts)
        calls = counts.get("calls", m["calls"])
        self.raw(KIND["step_end"], flag,
                 STEP_END.pack(st, pid, r, w, t, c["proposed"], c["accepted"], c["committed"],
                               c["emitted"], c["reasoning"], c["visible"], c["control"],
                               calls, 3, 0, b"\0" * 12))

    def call(self, layer, pairs, routes, hits, ram=0, file=0, la_gpu=0, la_nvme=0, slots=3801,
             service_us=1000, copied=0, read=0, flags=0, sequence=None, pass_index=None, step=None):
        st = self.open_step if step is None else step
        if st not in self.step_meta:
            # Unmatched-step call for negative tests: emit raw record without step bookkeeping.
            self.next_call_id += 1
            call_id = self.next_call_id
            seq = 0 if (flags & CALL_SWEEP) else (self.next_seq if sequence is None else sequence)
            if not (flags & CALL_SWEEP):
                self.next_seq = max(self.next_seq, seq + 1)
            self.raw(KIND["call"], flags,
                     CALL.pack(st, call_id, seq, service_us, copied, read, layer, pairs, routes,
                               hits, ram, file, la_gpu, la_nvme, pass_index or 0, slots))
            self.calls_by_id[call_id] = {"step": st, "expected_rows": pairs // self.top_k}
            return call_id
        m = self.step_meta[st]
        sweep = bool(flags & CALL_SWEEP)
        chunk = bool(flags & CALL_CHUNK)
        if sweep:
            seq = 0 if sequence is None else sequence
            if pass_index is None:
                if chunk:
                    pass_index = m["cur_sweep_pass"]
                else:
                    if m["last_sweep_layer"] < 0 or layer <= m["last_sweep_layer"]:
                        m["cur_sweep_pass"] = m["sweep_pass_count"]
                        m["sweep_pass_count"] += 1
                    m["last_sweep_layer"] = layer
                    pass_index = m["cur_sweep_pass"]
            if not chunk:
                m["pass_widths"][("sweep", pass_index)] = max(
                    m["pass_widths"].get(("sweep", pass_index), 0), pairs // self.top_k)
        else:
            seq = self.next_seq if sequence is None else sequence
            self.next_seq = max(self.next_seq, seq + 1)
            if pass_index is None:
                pass_index = (seq - m["base_seq"] - 1) // self.layers if self.layers else 0
            pass_width = pairs // self.top_k
            m["pass_widths"][("body", pass_index)] = pass_width
        self.next_call_id += 1
        call_id = self.next_call_id
        m["calls"] += 1
        self.calls_by_id[call_id] = {"step": st, "expected_rows": pairs // self.top_k}
        self.raw(KIND["call"], flags,
                 CALL.pack(st, call_id, seq, service_us, copied, read, layer, pairs, routes, hits,
                           ram, file, la_gpu, la_nvme, pass_index, slots))
        return call_id

    def call_with_rows(self, layer, rows, *, hit_masks=None, file_masks=None, ratio=1.0,
                       flags=0, sequence=None, pass_index=None, step=None, routes=None,
                       hits=None, call_id_override=None, **kw):
        hit_masks = hit_masks if hit_masks is not None else [0xFFFF] * len(rows)
        file_masks = file_masks if file_masks is not None else [0] * len(rows)
        distinct, resident = set(), set()
        for ids, hit in zip(rows, hit_masks):
            distinct.update(ids)
            resident.update(e for j, e in enumerate(ids) if hit >> j & 1)
        if routes is None:
            routes = len(distinct)
        if hits is None:
            hits = len(resident)
        call_id = self.call(layer, len(rows) * self.top_k, routes, hits, flags=flags,
                            sequence=sequence, pass_index=pass_index, step=step, **kw)
        if call_id_override is not None:
            # Replace the emitted Call record's call_id (for duplicate-call-id negative tests).
            rec = bytearray(self.records[-1])
            payload = CALL.unpack(rec[8:60])
            payload = (payload[0], call_id_override) + payload[2:]
            rec[8:60] = CALL.pack(*payload)
            rec[60:64] = struct.pack("<I", zlib.crc32(bytes(rec[:60])) & 0xFFFFFFFF)
            self.records[-1] = bytes(rec)
            self.calls_by_id[call_id_override] = self.calls_by_id.pop(call_id)
            call_id = call_id_override
        for row, (ids, hit, file) in enumerate(zip(rows, hit_masks, file_masks)):
            self.route(call_id, row, ids, hit_mask=hit, file_mask=file, ratio=ratio)
        return call_id

    def body_pass(self, token_rows=1, flags=0, layers=None, rows_fn=None, **kw):
        layers = list(range(self.layers)) if layers is None else layers
        first_id = None
        for layer in layers:
            rows = ([rows_fn(layer, r) for r in range(token_rows)] if rows_fn is not None
                    else [ids_for(layer, r) for r in range(token_rows)])
            cid = self.call_with_rows(layer, rows, flags=flags, **kw)
            if first_id is None:
                first_id = cid
        return first_id

    def route(self, call_id, row, ids, hit_mask=0, file_mask=0, ratio=1.0, step=None):
        padded = list(ids) + [0] * (16 - len(ids))
        info = self.calls_by_id.get(call_id, {})
        st = info.get("step", 0) if step is None else step
        self.routes += 1
        self.raw(KIND["route"], 0, ROUTE.pack(st, call_id, row, len(ids), *padded, hit_mask,
                                              file_mask, ratio))

    def activity(self, cls, start, end, stream=1, correlation=0, graph=0, node=0, nbytes=0,
                 name_hash=0, name=None):
        if name is not None:
            self.stream(KERNEL_NAME_STREAM, name, fnv1a32(name))
            name_hash = fnv1a32(name)
        if isinstance(cls, str):
            cls = {"kernel": 1, "wait_kernel": 2, "memcpy_h2d": 3, "memcpy_d2h": 4, "memcpy_d2d": 5,
                   "memcpy_other": 6, "memset": 7, "wait_ready_kernel": 8, "wave_wait_kernel": 9,
                   "retire_wait_kernel": 10}[cls]
        self.raw(KIND["activity"], 0, ACTIVITY_S.pack(cls, b"\0" * 3, stream, correlation, graph,
                                                      node, start, end, nbytes, name_hash))

    def wait(self, step, sequence, layer, domain, enter, exit_, lost=0, flags=0):
        did = domain if isinstance(domain, int) else {"host_steady": 1, "gpu_global": 2, "cupti": 3}[domain]
        self.raw(KIND["wait"], flags,
                 WAIT.pack(step, sequence, layer, did, 0, lost, enter, exit_, b"\0" * 20))

    def request(self, request, event, finish=0, prompt=0, reused=0, generated=0, reasoning=0, t=0):
        self.raw(KIND["request"], 0, REQUEST_S.pack(request, event, finish, 0, prompt, reused,
                                                    generated, reasoning, t, b"\0" * 16))

    def stream(self, stream, name, name_hash=0):
        self.raw(KIND["stream"], 0, STREAM.pack(stream, name_hash, name.encode()[:43]))

    def clock(self, ref_before, host_before, ref_after=None, host_after=None):
        if ref_after is None:
            ref_after = ref_before + 100
        if host_after is None:
            host_after = host_before + 40
        self.raw(KIND["clock"], 0, CLOCK.pack(ref_before, host_before, ref_after, host_after,
                                              b"\0" * 20))

    def footer(self, status=0, dropped=0, records=None, steps=None, routes=None, nbytes=None):
        n = len(self.records)
        self.raw(KIND["footer"], 0, FOOTER.pack(status, b"\0" * 3,
                                                n if records is None else records,
                                                dropped,
                                                n * RECORD if nbytes is None else nbytes,
                                                self.steps if steps is None else steps,
                                                self.routes if routes is None else routes,
                                                b"\0" * 12))

    def bytes(self) -> bytes:
        return b"".join(self.records)

    def write(self, path):
        Path(path).write_bytes(self.bytes())
        return path


def ids_for(layer, row, k=TOP_K):
    """Row ids: an expert may repeat across rows, never within a row."""
    return [(layer * 37 + row * 11 + j * 7) % EXPERTS for j in range(k)]


def valid(name, *, cancel=False, rows=2):
    """A complete revision-4 capture: prefill (sweep), verify (body + waits), decode (body)."""
    b = Builder()
    b.stream(1, "compute")
    b.stream(2, "copies")
    b.clock(1_000_000, 500_000, 1_000_100, 500_040)  # ref = host + 500_000 (approx)
    b.request(7, 1, prompt=61, reused=0, t=1_500_000)  # begin
    # Step 1: prefill of two tokens, served by sweep plans (one sweep pass, width 2).
    b.step_begin(1, "prefill", rows=1, width=2, t=2_000_000)
    for layer in range(LAYERS):
        b.call_with_rows(layer, [ids_for(layer, 0), ids_for(layer, 1)],
                         hit_masks=[1, 0], file_masks=[0xFFFF, 0xFFFF], copied=1_000_000,
                         read=400_000, flags=CALL_SWEEP)
    b.step_end(1, "prefill", t=2_500_000)
    # Step 2: speculative verify at width `rows` (body pass of `rows` tokens).
    b.step_begin(2, "verify", rows=1, width=rows, t=3_000_000)
    for layer in range(LAYERS):
        b.call_with_rows(layer, [ids_for(layer, r + 2) for r in range(rows)],
                         hit_masks=[0xFFFE] * rows, file_masks=[0x3] * rows, ram=1, file=1,
                         la_gpu=1, la_nvme=1, copied=2048, read=0, flags=CALL_CPU)
    # GPU timeline in Cupti domain (3.10..3.40ms): wait_phase 3.10-3.40 overlaps gemm 3.05-3.20
    # and memcpy 3.15-3.25. Retire kernel 3.42-3.50 waits for release (reported separately).
    b.activity(2, 3_100_000, 3_400_000, stream=1, graph=5, node=9, name="wait_phase")
    b.activity(1, 3_050_000, 3_200_000, stream=1, graph=5, node=8, name="gemm_kernel")
    b.activity(3, 3_150_000, 3_250_000, stream=2, nbytes=2048)
    b.activity(10, 3_420_000, 3_500_000, stream=1, name="retire_request")
    b.wait(2, 2, 0, "cupti", 3_100_000, 3_400_000)
    b.step_end(2, "verify", t=3_600_000, proposed=rows - 1, accepted=rows - 1,
               committed=rows, emitted=rows, visible=rows)
    # Step 3: plain decode of one token.
    b.step_begin(3, "decode", rows=1, width=1, t=4_000_000)
    for layer in range(LAYERS):
        b.call_with_rows(layer, [ids_for(layer, 9)], hit_masks=[0xFFFF])
    b.step_end(3, "decode", t=4_200_000, committed=1, emitted=1, visible=1)
    if cancel:
        b.request(7, 3, finish=5, prompt=61, generated=3, t=4_300_000)  # cancel
    else:
        b.request(7, 2, finish=1, prompt=61, generated=3, t=4_300_000)  # finish
    b.footer()
    return b.write(name)


def legacy(name, *, top_k=10, lose_tail=False, v2=False):
    """V1 (10 ids) or V2 (kind 13/14, 16 ids) capture with a closing record."""
    out = bytearray()
    for i in range(3):
        out += struct.pack("<IIQQ", 1, 0, 100 + i * 10, 105 + i * 10)
    for layer in range(2):
        ids = ids_for(layer, 0, top_k)
        if not v2:
            out += struct.pack("<IIQQ4I10Hf", 3, 1, 1000, 0, layer, 3801, 0x3FF, 0, *ids[:10], 1.0)
        else:
            out += struct.pack("<IIQQ4I10Hf", 13, 1, 1000, 0, layer, 3801, 0xFFFF, 0xFFFF, *ids[:10], 1.0)
            if not (lose_tail and layer == 1):
                tail = (ids[10:20] + [0] * 10)[:10]
                out += struct.pack("<IIQQ4I10Hf", 14, 1, 0, 0, layer, top_k, 0, 0, *tail, 0.0)
    out += struct.pack("<IIQQ4I10Hf", 4, 1, 500, 900, 0, 0, 0, 0, *([0] * 10), 0.0)
    out += struct.pack("<IIQQ4I10Hf", 5, 0, 0, 0, 0, 0, 0, 0, *([0] * 10), 0.0)
    Path(name).write_bytes(bytes(out))
    return name


def simple_decode(b: Builder, width=1):
    b.step_begin(1, "decode", rows=1, width=width, t=2_000_000)
    b.body_pass(width, hit_masks=[0xFFFF] * width)
    b.step_end(1, "decode", t=3_000_000)


def all_fixtures(directory):
    d = Path(directory)
    d.mkdir(parents=True, exist_ok=True)
    made = {}
    made["valid16"] = valid(d / "valid16.bin")
    made["valid16_cancel"] = valid(d / "valid16_cancel.bin", cancel=True)
    made["legacy10"] = legacy(d / "legacy10.bin")
    made["legacy16"] = legacy(d / "legacy16.bin", top_k=16, v2=True)
    made["legacy_tail_lost"] = legacy(d / "legacy_tail_lost.bin", top_k=16, v2=True, lose_tail=True)

    data = Path(made["valid16"]).read_bytes()
    (d / "truncated.bin").write_bytes(data[:-2 * RECORD])
    (d / "no_footer.bin").write_bytes(data[:-RECORD])
    (d / "half_record.bin").write_bytes(data[:-1])
    bad = bytearray(data)
    bad[100] ^= 0x40
    (d / "corrupt_crc.bin").write_bytes(bytes(bad))
    recs = [data[i:i + RECORD] for i in range(0, len(data), RECORD)]
    recs[3], recs[4] = recs[4], recs[3]
    (d / "out_of_order.bin").write_bytes(b"".join(recs))
    mixed = bytearray(data)
    mixed[2 * RECORD:2 * RECORD + 4] = struct.pack("<I", 3)
    (d / "mixed_schema.bin").write_bytes(bytes(mixed))
    oldv = bytearray(data)
    struct.pack_into("<I", oldv, 8, 3)  # version field in header payload
    struct.pack_into("<I", oldv, 60, zlib.crc32(bytes(oldv[:60])) & 0xFFFFFFFF)
    (d / "old_version3.bin").write_bytes(bytes(oldv))

    for label, status in (("dropped", 1), ("overflow", 2), ("aborted", 4)):
        b = Builder()
        b.step_begin(1, "decode", width=1)
        b.body_pass(1)
        b.step_end(1, "decode")
        b.footer(status=status, dropped=7 if label == "dropped" else 0)
        b.write(d / f"footer_{label}.bin")

    b = Builder()
    b.step_begin(1, "decode", width=1)
    for layer in (0, 1, 3):
        b.call_with_rows(layer, [ids_for(layer, 0)], sequence=b.next_seq)
    b.step_end(1, "decode")
    b.footer()
    b.write(d / "incomplete_pass.bin")

    # Decode step whose layer-1 Call says pairs=32 (width 2) but holds only one route row.
    b = Builder()
    b.step_begin(1, "decode", width=2)
    for layer in range(LAYERS):
        if layer == 1:
            cid = b.call(layer, 2 * TOP_K, TOP_K, TOP_K)
            b.route(cid, 0, ids_for(layer, 0), hit_mask=0xFFFF)
        else:
            b.call_with_rows(layer, [ids_for(layer, 0)], hit_masks=[0xFFFF])
    b.step_end(1, "decode")
    b.footer()
    b.write(d / "missing_route_row.bin")

    b = Builder()
    b.step_begin(1, "decode", width=1)
    for layer in range(LAYERS):
        ids = ids_for(layer, 0)[:10]
        cid = b.call(layer, TOP_K, TOP_K, TOP_K)
        b.raw(KIND["route"], 0, ROUTE.pack(1, cid, 0, 10, *(ids + [0] * 6), 0x3FF, 0, 1.0))
        b.routes += 1
    b.step_end(1, "decode")
    b.footer()
    b.write(d / "ten_of_sixteen.bin")

    b = Builder()
    b.raw(KIND["call"], 0x80, CALL.pack(1, 1, 1, 1000, 0, 0, 0, TOP_K, 1, 1, 0, 0, 0, 0, 0, 0))
    b.footer()
    b.write(d / "orphan_call.bin")

    b = Builder()
    b.step_begin(1, "decode", width=1)
    b.raw(KIND["step_end"], 1, STEP_END.pack(1, 4, 1, 1, 3_000_000, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
                                             b"\0" * 12))
    b.footer()
    b.write(d / "no_forward.bin")

    for fname, mutate in (("id_out_of_range", "range"), ("duplicate_in_row", "dup")):
        b = Builder()
        b.step_begin(1, "decode", width=1)
        for layer in range(LAYERS):
            ids = ids_for(layer, 0)
            if layer == 2 and mutate == "range":
                ids[3] = EXPERTS + 1
            elif layer == 2 and mutate == "dup":
                ids[5] = ids[2]
            # Build Call/Route explicitly so duplicate/out-of-range ids are not masked by
            # Builder.call_with_rows' distinct-set computation.
            cid = b.call(layer, TOP_K, len(set(ids)), 1, flags=0)
            b.route(cid, 0, ids, hit_mask=1)
        b.step_end(1, "decode")
        b.footer()
        b.write(d / f"{fname}.bin")
    b = Builder()
    b.step_begin(1, "decode", width=1)
    b.step_end(1, "decode", t=2_500_000)
    b.step_end(1, "decode", t=2_600_000)
    b.footer()
    b.write(d / "step_end_without_open.bin")
    return made


if __name__ == "__main__":
    import sys
    for name, path in all_fixtures(sys.argv[1] if len(sys.argv) > 1 else "fixtures").items():
        print(f"{name}\t{path}")
