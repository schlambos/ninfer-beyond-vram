#!/usr/bin/env python3
"""Synthetic RouteTrace files: valid V3 captures and each way a capture can be wrong.

The builder mirrors core/route_trace_format.h. tools/hy4_t6/test_routetrace.py reads every file
with routetrace.py and checks that the valid ones are accepted and each invalid one is rejected
for its own reason.
"""
from __future__ import annotations

import struct
import zlib
from pathlib import Path

from routetrace import (CALL, CALL_CHUNK, CALL_CPU, CALL_SWEEP, CALL_WIDE, CLOCK, FOOTER,
                        HDR, KERNEL_NAME_STREAM, KIND, MAGIC, RECORD, REQUEST_EVENT, REQUEST_S,
                        ROUTE, STATUS, STEP_BEGIN, STEP_END, STREAM, WAIT, fnv1a32)

TOP_K = 16
LAYERS = 4
EXPERTS = 512


class Builder:
    def __init__(self, top_k=TOP_K, layers=LAYERS, experts=EXPERTS, cupti=True, limit=1 << 30):
        self.top_k, self.layers, self.experts = top_k, layers, experts
        self.cupti, self.limit = cupti, limit
        self.records = []
        self.steps = 0
        self.routes = 0
        self.header()

    def raw(self, kind, flags, payload, seq=None, crc=True):
        seq = len(self.records) if seq is None else seq
        head = struct.pack("<HBBI", MAGIC, kind, flags, seq)
        body = head + payload
        tail = struct.pack("<I", zlib.crc32(body) & 0xFFFFFFFF) if crc else struct.pack("<I", 0)
        self.records.append(body + tail)
        return seq

    def header(self):
        self.raw(KIND["header"], 0, HDR.pack(3, RECORD, self.top_k, self.layers, self.experts, 3,
                                             1 if self.cupti else 0, 1_000_000, self.limit, 4242,
                                             b"\0" * 16))

    def step_begin(self, step, phase, rows=1, width=0, request=7, t=2_000_000):
        self.steps += 1
        self.raw(KIND["step_begin"], 0, STEP_BEGIN.pack(step, phase, rows, width, request, t, b"\0" * 28))

    def step_end(self, step, phase, rows=1, width=1, t=3_000_000, **counts):
        c = {"proposed": 0, "accepted": 0, "committed": 0, "emitted": 0, "reasoning": 0,
             "visible": 0, "control": 0}
        c.update(counts)
        self.raw(KIND["step_end"], 0, STEP_END.pack(step, phase, rows, width, t, c["proposed"],
                                                    c["accepted"], c["committed"], c["emitted"],
                                                    c["reasoning"], c["visible"], c["control"],
                                                    counts.get("calls", 0), 3, 0, b"\0" * 12))

    def call(self, step, index, layer, pairs, routes, hits, ram=0, file=0, la_gpu=0, la_nvme=0,
             slots=3801, service=1000, copied=0, read=0, flags=0):
        self.raw(KIND["call"], flags, CALL.pack(step, index, layer, pairs, routes, hits, ram, file,
                                                la_gpu, la_nvme, slots, service, copied, read))

    def call_with_rows(self, step, index, layer, rows, *, hit_masks=None, file_masks=None,
                       ratio=1.0, **kw):
        """A call record and its rows, with routes and hits counted from the rows themselves."""
        hit_masks = hit_masks or [0] * len(rows)
        file_masks = file_masks or [0] * len(rows)
        distinct, resident = set(), set()
        for ids, hit in zip(rows, hit_masks):
            distinct.update(ids)
            resident.update(e for j, e in enumerate(ids) if hit >> j & 1)
        self.call(step, index, layer, len(rows) * self.top_k, len(distinct), len(resident), **kw)
        for row, (ids, hit, file) in enumerate(zip(rows, hit_masks, file_masks)):
            self.route(step, index, row, ids, hit_mask=hit, file_mask=file, ratio=ratio)

    def route(self, step, index, row, ids, hit_mask=0, file_mask=0, ratio=1.0):
        padded = list(ids) + [0] * (16 - len(ids))
        self.routes += 1
        self.raw(KIND["route"], 0, ROUTE.pack(step, index, row, len(ids), *padded, hit_mask,
                                              file_mask, ratio))

    def activity(self, cls, start, end, stream=1, correlation=0, graph=0, node=0, nbytes=0,
                 name_hash=0):
        self.raw(KIND["activity"], 0, ACTIVITY_S_PACK(cls, stream, correlation, graph, node, start,
                                                      end, nbytes, name_hash))

    def wait(self, step, sequence, layer, domain, enter, exit_, lost=0):
        self.raw(KIND["wait"], 0, WAIT.pack(step, sequence, layer, domain, 0, lost, enter, exit_,
                                            b"\0" * 20))

    def request(self, request, event, finish=0, prompt=0, reused=0, generated=0, reasoning=0, t=0):
        self.raw(KIND["request"], 0, REQUEST_S.pack(request, event, finish, 0, prompt, reused,
                                                    generated, reasoning, t, b"\0" * 16))

    def stream(self, stream, name, name_hash=0):
        self.raw(KIND["stream"], 0, STREAM.pack(stream, name_hash, name.encode()[:43]))

    def clock(self, before, gpu, after, host):
        self.raw(KIND["clock"], 0, CLOCK.pack(before, gpu, after, host, b"\0" * 20))

    def footer(self, status=0, dropped=0, records=None, steps=None, routes=None,
               nbytes=None):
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


def ACTIVITY_S_PACK(cls, stream, correlation, graph, node, start, end, nbytes, name_hash):
    from routetrace import ACTIVITY_S
    return ACTIVITY_S.pack(cls, b"\0" * 3, stream, correlation, graph, node, start, end, nbytes,
                           name_hash)


def ids_for(layer, row, k=TOP_K):
    """Row ids: an expert may repeat across rows, never within a row."""
    return [(layer * 37 + row * 11 + j * 7) % EXPERTS for j in range(k)]


def valid(name, *, cancel=False, rows=2):
    """A complete capture: a prefill step, a verify step of `rows` rows, a decode step."""
    b = Builder()
    b.stream(1, "compute")
    b.stream(2, "copies")
    b.stream(KERNEL_NAME_STREAM, "wait_phase", fnv1a32("wait_phase"))
    b.clock(1_000_000, 5_000_000, 1_000_100, 900_000)
    b.request(7, 1, prompt=61, reused=0, t=1_500_000)  # begin
    # Step 1: prefill of two tokens, one pass over every MoE layer, served by the sweep plan.
    b.step_begin(1, 2, rows=1, width=2, t=2_000_000)
    idx = 0
    for layer in range(LAYERS):
        idx += 1
        b.call_with_rows(1, idx, layer, [ids_for(layer, 0), ids_for(layer, 1)],
                         hit_masks=[1, 0], file_masks=[0xFFFF, 0xFFFF], copied=1_000_000,
                         read=400_000, flags=CALL_SWEEP)
    b.step_end(1, 2, rows=1, width=2, t=2_500_000, calls=idx)
    # Step 2: a speculative round verifying `rows` rows; the ids of one row repeat in the next.
    b.step_begin(2, 5, rows=1, width=rows, t=3_000_000)
    idx = 0
    for layer in range(LAYERS):
        idx += 1
        b.call_with_rows(2, idx, layer, [ids_for(layer, r + 2) for r in range(rows)],
                         hit_masks=[0xFFFE] * rows, file_masks=[0x3] * rows, ram=1, file=1,
                         la_gpu=1, la_nvme=1, copied=2048, read=0, flags=CALL_CPU)
    b.activity(2, 3_100_000, 3_400_000, stream=1, graph=5, node=9,
               name_hash=fnv1a32("wait_phase"))
    b.activity(1, 3_050_000, 3_200_000, stream=1, graph=5, node=8, name_hash=fnv1a32("gemm"))
    b.activity(3, 3_150_000, 3_250_000, stream=2, nbytes=2048)
    b.wait(2, 11, 0, 3, 3_100_000, 3_400_000)
    b.step_end(2, 5, rows=1, width=rows, t=3_600_000, proposed=rows - 1, accepted=rows - 1,
               committed=rows, emitted=rows, visible=rows, calls=idx)
    # Step 3: plain decode of one token.
    b.step_begin(3, 4, rows=1, width=1, t=4_000_000)
    idx = 0
    for layer in range(LAYERS):
        idx += 1
        b.call_with_rows(3, idx, layer, [ids_for(layer, 9)], hit_masks=[0xFFFF])
    b.step_end(3, 4, rows=1, width=1, t=4_200_000, committed=1, emitted=1, visible=1, calls=idx)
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


def all_fixtures(directory):
    d = Path(directory)
    d.mkdir(parents=True, exist_ok=True)
    made = {}
    made["valid16"] = valid(d / "valid16.bin")
    made["valid16_cancel"] = valid(d / "valid16_cancel.bin", cancel=True)
    made["legacy10"] = legacy(d / "legacy10.bin")
    made["legacy16"] = legacy(d / "legacy16.bin", top_k=16, v2=True)
    made["legacy_tail_lost"] = legacy(d / "legacy_tail_lost.bin", top_k=16, v2=True, lose_tail=True)

    # Truncated: the valid file without its last records.
    data = Path(made["valid16"]).read_bytes()
    (d / "truncated.bin").write_bytes(data[:-2 * RECORD])
    # No footer at all.
    (d / "no_footer.bin").write_bytes(data[:-RECORD])
    # CRC: one flipped payload byte.
    bad = bytearray(data)
    bad[100] ^= 0x40
    (d / "corrupt_crc.bin").write_bytes(bytes(bad))
    # Sequence: two records swapped.
    recs = [data[i:i + RECORD] for i in range(0, len(data), RECORD)]
    recs[3], recs[4] = recs[4], recs[3]
    (d / "out_of_order.bin").write_bytes(b"".join(recs))
    # Mixed schema: a V1 step record in a V3 file.
    mixed = bytearray(data)
    mixed[2 * RECORD:2 * RECORD + 4] = struct.pack("<I", 3)
    (d / "mixed_schema.bin").write_bytes(bytes(mixed))
    # Footer status: dropped, overflow, aborted.
    for label, status in (("dropped", 1), ("overflow", 2), ("aborted", 4)):
        b = Builder()
        b.step_begin(1, 4, width=1)
        idx = 0
        for layer in range(LAYERS):
            idx += 1
            b.call(1, idx, layer, TOP_K, TOP_K, TOP_K)
            b.route(1, idx, 0, ids_for(layer, 0), hit_mask=0xFFFF)
        b.step_end(1, 4, width=1, calls=idx)
        b.footer(status=status, dropped=7 if label == "dropped" else 0)
        b.write(d / f"footer_{label}.bin")
    # A pass that skips a layer.
    b = Builder()
    b.step_begin(1, 4, width=1)
    idx = 0
    for layer in (0, 1, 3):
        idx += 1
        b.call_with_rows(1, idx, layer, [ids_for(layer, 0)], hit_masks=[0xFFFF])
    b.step_end(1, 4, width=1, calls=idx)
    b.footer()
    b.write(d / "incomplete_pass.bin")
    # Ten of sixteen ids in a top_k 16 capture.
    b = Builder()
    b.step_begin(1, 4, width=1)
    idx = 0
    for layer in range(LAYERS):
        idx += 1
        b.call(1, idx, layer, TOP_K, TOP_K, TOP_K)
        ids = ids_for(layer, 0)[:10]
        b.raw(KIND["route"], 0, ROUTE.pack(1, idx, 0, 10, *(ids + [0] * 6), 0x3FF, 0, 1.0))
    b.step_end(1, 4, width=1, calls=idx)
    b.footer()
    b.write(d / "ten_of_sixteen.bin")
    # A call with no open step.
    b = Builder()
    b.call(1, 1, 0, TOP_K, TOP_K, TOP_K, flags=0x80)  # orphan flag, no open step
    b.footer()
    b.write(d / "orphan_call.bin")
    # A decode step that ran no forward.
    b = Builder()
    b.step_begin(1, 4, width=1)
    b.raw(KIND["step_end"], 1, STEP_END.pack(1, 4, 1, 1, 3_000_000, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
                                             b"\0" * 12))
    b.footer()
    b.write(d / "no_forward.bin")
    # An expert id outside the model.
    b = Builder()
    b.step_begin(1, 4, width=1)
    idx = 0
    for layer in range(LAYERS):
        idx += 1
        ids = ids_for(layer, 0)
        if layer == 2:
            ids[3] = EXPERTS + 1
            b.call(1, idx, layer, TOP_K, TOP_K, TOP_K)
            b.route(1, idx, 0, ids, hit_mask=0xFFFF)
        else:
            b.call_with_rows(1, idx, layer, [ids], hit_masks=[0xFFFF])
    b.step_end(1, 4, width=1, calls=idx)
    b.footer()
    b.write(d / "id_out_of_range.bin")
    # The same expert twice in one row.
    b = Builder()
    b.step_begin(1, 4, width=1)
    idx = 0
    for layer in range(LAYERS):
        idx += 1
        ids = ids_for(layer, 0)
        if layer == 2:
            ids[5] = ids[2]
            b.call(1, idx, layer, TOP_K, TOP_K, TOP_K)
            b.route(1, idx, 0, ids, hit_mask=0xFFFF)
        else:
            b.call_with_rows(1, idx, layer, [ids], hit_masks=[0xFFFF])
    b.step_end(1, 4, width=1, calls=idx)
    b.footer()
    b.write(d / "duplicate_in_row.bin")
    return made


if __name__ == "__main__":
    import sys
    for name, path in all_fixtures(sys.argv[1] if len(sys.argv) > 1 else "fixtures").items():
        print(f"{name}\t{path}")
