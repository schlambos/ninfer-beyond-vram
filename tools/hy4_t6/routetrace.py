#!/usr/bin/env python3
"""RouteTrace reader for NInfer: V1 (Mistral 5), V2 (M4 kind 13/14) and V3 (Hy4-Flash, T6).

A V3 file is accepted only if it is provably complete: fixed 64-byte records, a header, a footer
whose status is Complete, contiguous record numbers, CRC-32 on every record, and steps whose
calls form whole forward passes (every MoE layer once, in order, at the step's width). Truncated,
overflowed, dropped, mixed-schema and out-of-order files are rejected with the reason; a route
row that lacks its partner is never read as a shorter complete row.

Usage:
  routetrace.py check FILE            # exit 0 when accepted, 1 when rejected; prints the reason
  routetrace.py summary FILE [--json OUT]
  routetrace.py steps FILE [--json OUT]
"""
from __future__ import annotations

import argparse
import json
import struct
import sys
import zlib
from dataclasses import dataclass, field

MAGIC = 0x3352
RECORD = 64
PAYLOAD = 52
MAX_IDS = 16

KIND = {"header": 1, "step_begin": 2, "step_end": 3, "call": 4, "route": 5, "activity": 6,
        "wait": 7, "request": 8, "stream": 9, "clock": 10, "footer": 15}
KIND_NAME = {v: k for k, v in KIND.items()}
PHASE = {0: "unknown", 1: "warmup", 2: "prefill", 3: "prompt_tail", 4: "decode", 5: "verify",
         6: "control", 7: "deferred", 8: "idle"}
STRICT_PHASES = {"prefill", "prompt_tail", "decode", "verify", "control"}
ACTIVITY = {1: "kernel", 2: "wait_kernel", 3: "memcpy_h2d", 4: "memcpy_d2h", 5: "memcpy_d2d",
            6: "memcpy_other", 7: "memset"}
DOMAIN = {1: "host_steady", 2: "gpu_global", 3: "cupti"}
REQUEST_EVENT = {1: "begin", 2: "finish", 3: "cancel", 4: "fail"}
STATUS = {0: "complete", 1: "dropped", 2: "overflow", 3: "io_error", 4: "aborted"}
CALL_WIDE, CALL_SWEEP, CALL_CPU, CALL_ORPHAN, CALL_CHUNK = 1, 2, 4, 0x80, 8
KERNEL_NAME_STREAM = 0xFFFFFFFF

HDR = struct.Struct("<IIHHHBBQQI16s")
STEP_BEGIN = struct.Struct("<IBBHQQ28s")
STEP_END = struct.Struct("<IBBHQHHHHHHHHII12s")
CALL = struct.Struct("<IIHHHHHHHHIQQQ")
ROUTE = struct.Struct("<IIHH16HHHf")
ACTIVITY_S = struct.Struct("<B3sIIIQQQQI")
WAIT = struct.Struct("<IIHBBIQQ20s")
REQUEST_S = struct.Struct("<QBBHIIIIQ16s")
STREAM = struct.Struct("<II44s")
CLOCK = struct.Struct("<QQQQ20s")
FOOTER = struct.Struct("<B3sIQQQQ12s")
for _s in (HDR, STEP_BEGIN, STEP_END, CALL, ROUTE, ACTIVITY_S, WAIT, REQUEST_S, STREAM, CLOCK, FOOTER):
    assert _s.size == PAYLOAD, _s.size


class Rejected(Exception):
    pass


def fnv1a32(name: str) -> int:
    h = 2166136261
    for ch in name.encode():
        h = ((h ^ ch) * 16777619) & 0xFFFFFFFF
    return h


def _u16_mask(mask: int, bits: int) -> int:
    return mask & ((1 << bits) - 1)


@dataclass
class Call:
    step: int
    index: int
    layer: int
    pairs: int
    routes: int
    hits: int
    ram: int
    file: int
    la_gpu: int
    la_nvme: int
    slots: int
    service_ns: int
    copied_bytes: int
    read_bytes: int
    flags: int
    rows: dict = field(default_factory=dict)  # row -> (ids, hit_mask, file_mask)

    @property
    def sweep(self) -> bool:
        return bool(self.flags & CALL_SWEEP)

    @property
    def chunk(self) -> bool:
        return bool(self.flags & CALL_CHUNK)

    @property
    def route_bearing(self) -> bool:
        return not self.chunk


@dataclass
class Step:
    index: int
    phase: str
    rows: int
    request: int
    t_begin: int
    t_end: int = 0
    width: int = 0
    proposed: int = 0
    accepted: int = 0
    committed: int = 0
    emitted: int = 0
    reasoning: int = 0
    visible: int = 0
    control: int = 0
    calls: int = 0
    minflt: int = 0
    majflt: int = 0
    no_forward: bool = False
    call_list: list = field(default_factory=list)

    @property
    def passes(self) -> list:
        out, current = [], []
        for c in self.call_list:
            if not c.route_bearing:
                continue
            if current and c.layer <= current[-1].layer:
                out.append(current)
                current = []
            current.append(c)
        if current:
            out.append(current)
        return out


class Trace:
    def __init__(self) -> None:
        self.header: dict = {}
        self.steps: list = []
        self.calls: list = []
        self.activity: list = []
        self.waits: list = []
        self.requests: list = []
        self.streams: dict = {}
        self.kernel_names: dict = {}
        self.clocks: list = []
        self.footer: dict = {}
        self.records: int = 0
        self.version: int = 3
        self.notes: list = []

    # -- derived -------------------------------------------------------------------------------
    def wait_intervals(self):
        return [(a["start"], a["end"]) for a in self.activity if a["cls"] == "wait_kernel"]

    def busy_intervals(self):
        return [(a["start"], a["end"]) for a in self.activity]

    def step_window(self, step):
        return (step.t_begin, step.t_end)


def union(intervals):
    out = []
    for a, b in sorted(intervals):
        if out and a <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], b))
        else:
            out.append((a, b))
    return out


def total(intervals):
    return sum(b - a for a, b in union(intervals))


def intersect(x, y):
    """Total length of the intersection of two interval sets."""
    xs, ys = union(x), union(y)
    i = j = 0
    acc = 0
    while i < len(xs) and j < len(ys):
        a = max(xs[i][0], ys[j][0])
        b = min(xs[i][1], ys[j][1])
        if b > a:
            acc += b - a
        if xs[i][1] < ys[j][1]:
            i += 1
        else:
            j += 1
    return acc


def within(window, intervals):
    a, b = window
    return [(max(a, s), min(b, e)) for s, e in intervals if min(b, e) > max(a, s)]


# ------------------------------------------------------------------------------------------------
def read_v3(data: bytes) -> Trace:
    if len(data) < 2 * RECORD:
        raise Rejected(f"file of {len(data)} bytes holds no header and footer")
    if len(data) % RECORD:
        raise Rejected(f"file of {len(data)} bytes is not a whole number of {RECORD}-byte records")
    n = len(data) // RECORD
    t = Trace()
    t.records = n
    open_step = None
    last_step = 0
    call_seq = 0
    footer_index = None
    for i in range(n):
        rec = data[i * RECORD:(i + 1) * RECORD]
        magic, kind, flags, seq = struct.unpack_from("<HBBI", rec, 0)
        if magic != MAGIC:
            raise Rejected(f"record {i}: magic {magic:#x} is not a V3 record (mixed schema)")
        if kind not in KIND_NAME:
            raise Rejected(f"record {i}: unknown kind {kind}")
        if seq != i:
            raise Rejected(f"record {i}: sequence {seq} (records lost or reordered)")
        if zlib.crc32(rec[:60]) & 0xFFFFFFFF != struct.unpack_from("<I", rec, 60)[0]:
            raise Rejected(f"record {i}: CRC mismatch")
        payload = rec[8:60]
        if i == 0 and kind != KIND["header"]:
            raise Rejected("first record is not the header")
        if kind == KIND["header"]:
            if i != 0:
                raise Rejected("a second header")
            (version, rbytes, top_k, layers, experts, clock, cupti, start, limit, pid,
             _) = HDR.unpack(payload)
            if version != 3 or rbytes != RECORD:
                raise Rejected(f"unsupported version {version} / record size {rbytes}")
            if not 1 <= top_k <= MAX_IDS or experts == 0:
                raise Rejected(f"header top_k {top_k}, experts {experts}")
            t.header = {"version": version, "top_k": top_k, "layers": layers, "experts": experts,
                        "clock": DOMAIN.get(clock, clock), "cupti": bool(cupti), "start_ns": start,
                        "limit_bytes": limit, "pid": pid}
        elif kind == KIND["step_begin"]:
            if open_step is not None:
                raise Rejected(f"record {i}: step {open_step.index} was left open")
            step, phase, rows, width, request, t_ns, _ = STEP_BEGIN.unpack(payload)
            if step != last_step + 1:
                raise Rejected(f"record {i}: step {step} does not follow {last_step}")
            if phase not in PHASE:
                raise Rejected(f"record {i}: unknown phase {phase}")
            last_step = step
            call_seq = 0
            open_step = Step(step, PHASE[phase], rows, request, t_ns, width=width)
            t.steps.append(open_step)
        elif kind == KIND["step_end"]:
            if open_step is None:
                raise Rejected(f"record {i}: step end without an open step")
            (step, phase, rows, width, t_ns, proposed, accepted, committed, emitted, reasoning,
             visible, control, calls, minflt, majflt, _) = STEP_END.unpack(payload)
            if step != open_step.index or PHASE.get(phase) != open_step.phase:
                raise Rejected(f"record {i}: step end does not match the open step")
            if open_step.request and t.steps and rows != open_step.rows:
                raise Rejected(f"record {i}: step row count changed")
            open_step.t_end = t_ns
            open_step.width = width
            open_step.proposed, open_step.accepted = proposed, accepted
            open_step.committed, open_step.emitted = committed, emitted
            open_step.reasoning, open_step.visible, open_step.control = reasoning, visible, control
            open_step.calls, open_step.minflt, open_step.majflt = calls, minflt, majflt
            open_step.no_forward = bool(flags & 1)
            if open_step.no_forward and open_step.phase in STRICT_PHASES:
                raise Rejected(f"record {i}: step {step} ({open_step.phase}) ran no forward")
            if calls != len(open_step.call_list):
                raise Rejected(f"record {i}: step {step} holds {len(open_step.call_list)} calls, "
                               f"its end record says {calls}")
            _check_step(open_step, t.header, i)
            open_step = None
        elif kind == KIND["call"]:
            (step, index, layer, pairs, routes, hits, ram, file_, la_gpu, la_nvme, slots,
             service, copied, read) = CALL.unpack(payload)
            if open_step is None or step != open_step.index:
                raise Rejected(f"record {i}: call outside step {step}")
            if flags & CALL_ORPHAN:
                raise Rejected(f"record {i}: call arrived with no open step")
            if layer >= max(t.header["layers"], 1):
                raise Rejected(f"record {i}: layer {layer} is outside the {t.header['layers']} MoE layers")
            if index != call_seq + 1:
                raise Rejected(f"record {i}: call index {index} does not follow {call_seq}")
            call_seq = index
            c = Call(step, index, layer, pairs, routes, hits, ram, file_, la_gpu, la_nvme, slots,
                     service, copied, read, flags)
            open_step.call_list.append(c)
            t.calls.append(c)
        elif kind == KIND["route"]:
            if open_step is None:
                raise Rejected(f"record {i}: route outside a step")
            step, index, row, count, *rest = ROUTE.unpack(payload)
            ids = rest[:MAX_IDS]
            hit_mask, file_mask, ratio = rest[MAX_IDS], rest[MAX_IDS + 1], rest[MAX_IDS + 2]
            if flags & 0x80:
                raise Rejected(f"record {i}: route arrived with no open step")
            if step != open_step.index:
                raise Rejected(f"record {i}: route of step {step} inside step {open_step.index}")
            if count != t.header["top_k"]:
                raise Rejected(f"record {i}: {count} ids, the header says top_k {t.header['top_k']}")
            call = next((c for c in reversed(open_step.call_list) if c.index == index), None)
            if call is None:
                raise Rejected(f"record {i}: route of call {index}, which has no call record")
            if row in call.rows:
                raise Rejected(f"record {i}: row {row} of call {index} twice")
            if row != len(call.rows):
                raise Rejected(f"record {i}: row {row} of call {index} out of order")
            used = ids[:count]
            if any(e >= t.header["experts"] for e in used):
                raise Rejected(f"record {i}: expert id outside 0..{t.header['experts'] - 1}")
            if len(set(used)) != count:
                raise Rejected(f"record {i}: an expert appears twice in one row")
            if _u16_mask(hit_mask, count) != hit_mask or _u16_mask(file_mask, count) != file_mask:
                raise Rejected(f"record {i}: mask bits outside the row")
            call.rows[row] = (tuple(used), hit_mask, file_mask, ratio)
        elif kind == KIND["activity"]:
            cls, _, stream, corr, graph, node, start, end, nbytes, name_hash = ACTIVITY_S.unpack(payload)
            if cls not in ACTIVITY:
                raise Rejected(f"record {i}: unknown activity class {cls}")
            if end < start or start == 0:
                raise Rejected(f"record {i}: activity interval end < start")
            t.activity.append({"cls": ACTIVITY[cls], "stream": stream, "correlation": corr,
                               "graph": graph, "node": node, "start": start, "end": end,
                               "bytes": nbytes, "name_hash": name_hash})
        elif kind == KIND["wait"]:
            step, sequence, layer, domain, _, lost, enter, exit_, _ = WAIT.unpack(payload)
            if flags & 0x80:
                raise Rejected(f"record {i}: wait arrived with no open step")
            if domain not in DOMAIN:
                raise Rejected(f"record {i}: unknown wait domain {domain}")
            if exit_ < enter:
                raise Rejected(f"record {i}: wait exit before enter")
            t.waits.append({"step": step, "sequence": sequence, "layer": layer,
                            "domain": DOMAIN[domain], "lost": lost, "enter": enter, "exit": exit_})
        elif kind == KIND["request"]:
            request, event, finish, _, prompt, reused, generated, reasoning, t_ns, _ = REQUEST_S.unpack(payload)
            if event not in REQUEST_EVENT:
                raise Rejected(f"record {i}: unknown request event {event}")
            t.requests.append({"request": request, "event": REQUEST_EVENT[event], "finish": finish,
                               "prompt_tokens": prompt, "reused_tokens": reused,
                               "generated": generated, "reasoning": reasoning, "t_ns": t_ns})
        elif kind == KIND["stream"]:
            stream, name_hash, name = STREAM.unpack(payload)
            text = name.split(b"\0", 1)[0].decode("utf-8", "replace")
            if stream == KERNEL_NAME_STREAM:
                t.kernel_names[name_hash] = text
            else:
                t.streams[stream] = text
        elif kind == KIND["clock"]:
            before, gpu, after, host, _ = CLOCK.unpack(payload)
            if not before <= after:
                raise Rejected(f"record {i}: clock bracket inverted")
            t.clocks.append({"cupti_before": before, "gpu": gpu, "cupti_after": after,
                             "host_steady": host})
        elif kind == KIND["footer"]:
            if i != n - 1:
                raise Rejected(f"record {i}: footer is not the last record")
            footer_index = i
            status, _, records, dropped, nbytes, steps, routes, _ = FOOTER.unpack(payload)
            t.footer = {"status": STATUS.get(status, status), "records": records,
                        "cupti_dropped": dropped, "bytes": nbytes, "steps": steps, "routes": routes}
    if footer_index is None:
        raise Rejected("no footer: the capture was truncated")
    if open_step is not None:
        raise Rejected(f"step {open_step.index} was left open")
    f = t.footer
    if f["status"] != "complete":
        raise Rejected(f"footer status {f['status']} ({f['cupti_dropped']} records lost)")
    if f["records"] != footer_index:
        raise Rejected(f"footer counts {f['records']} records, the file holds {footer_index}")
    if f["bytes"] != footer_index * RECORD:
        raise Rejected("footer byte count does not match the file")
    if f["steps"] != len(t.steps):
        raise Rejected(f"footer counts {f['steps']} steps, the file holds {len(t.steps)}")
    if f["routes"] != sum(len(c.rows) for c in t.calls):
        raise Rejected("footer route count does not match the route records")
    if t.steps and t.header.get("layers", 0) == 0:
        t.notes.append("header carries no layer count: passes are not checked")
    return t


def _check_step(step: Step, header: dict, record: int) -> None:
    top_k = header["top_k"]
    layers = header["layers"]
    for c in step.call_list:
        if c.chunk:
            if c.rows:
                raise Rejected(f"record {record}: a chunk-load call carries route rows")
            continue
        rows = len(c.rows)
        if rows * top_k != c.pairs:
            raise Rejected(f"record {record}: call {c.index} of step {step.index} holds {rows} "
                           f"rows x {top_k} ids, its record says {c.pairs} pairs")
        distinct, resident = set(), set()
        for row, (ids, hit_mask, _, _) in c.rows.items():
            for j, e in enumerate(ids):
                distinct.add(e)
                if hit_mask >> j & 1:
                    resident.add(e)
        if c.routes and c.routes != len(distinct):
            raise Rejected(f"record {record}: call {c.index} of step {step.index} routes "
                           f"{len(distinct)} distinct experts, its record says {c.routes}")
        if c.hits and c.hits != len(resident):
            raise Rejected(f"record {record}: call {c.index} of step {step.index} hits "
                           f"{len(resident)} resident experts, its record says {c.hits}")
        if c.hits + c.ram + c.file > c.routes:
            raise Rejected(f"record {record}: call {c.index} of step {step.index} counts more "
                           "hits and misses than routes")
    if not layers:
        return
    passes = step.passes
    for p in passes:
        if [c.layer for c in p] != list(range(layers)):
            raise Rejected(f"record {record}: step {step.index} has a pass over layers "
                           f"{[c.layer for c in p]}, not {layers} layers once in order")
    if step.phase in STRICT_PHASES:
        if len(passes) != 1:
            raise Rejected(f"record {record}: step {step.index} ({step.phase}) has {len(passes)} "
                           "passes, a step of one sequence runs one forward")
        if step.width and passes[0][0].pairs != step.width * top_k:
            raise Rejected(f"record {record}: step {step.index} ran {passes[0][0].pairs} pairs, "
                           f"its width {step.width} x {top_k} ids")
    elif step.phase in ("idle", "deferred") and passes:
        raise Rejected(f"record {record}: step {step.index} ({step.phase}) has route passes")


# ------------------------------------------------------------------------------------------------
def read_legacy(data: bytes) -> Trace:
    """V1/V2: 24-byte activity records and 64-byte step/route records, no header, no CRC."""
    t = Trace()
    t.version = 1
    pos = 0
    heads = {}
    complete = False
    step = 0
    while pos + 24 <= len(data):
        kind, _, a, b = struct.unpack_from("<IIQQ", data, pos)
        if kind in (1, 2):
            t.activity.append({"cls": "kernel" if kind == 1 else "memcpy_h2d", "start": a, "end": b,
                               "stream": 0, "correlation": 0, "graph": 0, "node": 0, "bytes": 0,
                               "name_hash": 0})
            pos += 24
            continue
        if pos + 64 > len(data):
            raise Rejected("legacy record cut short")
        (kind, step, a, b, f0, f1, f2, f3, *ids, ratio) = struct.unpack_from("<IIQQ4I10Hf", data, pos)
        pos += 64
        if kind == 3:
            t.calls.append({"legacy": True, "step": step, "layer": f0, "slots": f1, "hits": f2,
                            "file": f3, "ids": ids[:10], "service_ns": a, "ratio": ratio})
        elif kind == 13:
            heads.setdefault((step, f0), []).append((ids[:10], f1, f2, f3, a, ratio))
        elif kind == 14:
            queue = heads.get((step, f0))
            if not queue:
                raise Rejected(f"legacy tail of step {step} layer {f0} without a head")
            head = queue.pop(0)
            t.calls.append({"legacy": True, "v2": True, "step": step, "layer": f0,
                            "slots": head[1], "hits": head[2], "file": head[3],
                            "ids": head[0] + ids[:f1 - 10], "service_ns": head[4],
                            "ratio": head[5]})
        elif kind == 4:
            t.steps.append({"legacy": True, "index": step, "begin": a, "end": b,
                            "proposed": f0, "accepted": f1, "minflt": f2, "majflt": f3,
                            "prompt": ids[0], "idle": ids[1]})
        elif kind == 5:
            complete = True
        elif kind == 9:
            raise Rejected("legacy footer reports a failed capture")
        else:
            raise Rejected(f"legacy record of unknown kind {kind}")
    left = [k for k, v in heads.items() if v]
    if left:
        raise Rejected(f"legacy head records without their tail: {left}")
    if not complete:
        raise Rejected("legacy trace has no closing record: it was truncated")
    if pos != len(data):
        raise Rejected("legacy trace has trailing bytes")
    return t


def read(path: str) -> Trace:
    with open(path, "rb") as f:
        data = f.read()
    if len(data) >= 4 and struct.unpack_from("<H", data, 0)[0] == MAGIC:
        return read_v3(data)
    return read_legacy(data)


# ------------------------------------------------------------------------------------------------
def timing(t: Trace) -> dict:
    """CUPTI-domain intervals per step: how much of a wait was exposed and how much overlapped."""
    out = []
    for s in t.steps:
        window = (s.t_begin, s.t_end)
        if s.t_end <= s.t_begin:
            continue
        busy = within(window, t.busy_intervals())
        waits = within(window, t.wait_intervals())
        others = within(window, [(a["start"], a["end"]) for a in t.activity
                                 if a["cls"] != "wait_kernel"])
        out.append({
            "step": s.index, "phase": s.phase,
            "window_ns": s.t_end - s.t_begin,
            "gpu_busy_ns": total(busy),
            "wait_kernel_ns": total(waits),
            "wait_exposed_ns": total(waits) - intersect(waits, others),
            "wait_overlapped_ns": intersect(waits, others),
            "gpu_idle_ns": (s.t_end - s.t_begin) - total(busy),
            "wait_kernels": len(waits),
            "route_calls": len([c for c in s.call_list if c.route_bearing]),
        })
    return out


def summary(t: Trace) -> dict:
    by_phase = {}
    for s in t.steps:
        p = by_phase.setdefault(s.phase, {"steps": 0, "width": 0, "proposed": 0, "accepted": 0,
                                          "committed": 0, "emitted": 0, "reasoning": 0,
                                          "visible": 0, "control": 0})
        p["steps"] += 1
        for k in ("width", "proposed", "accepted", "committed", "emitted", "reasoning", "visible",
                  "control"):
            p[k] += getattr(s, k)
    bytes_by_class = {}
    for a in t.activity:
        bytes_by_class[a["cls"]] = bytes_by_class.get(a["cls"], 0) + a["bytes"]
    calls = [c for c in t.calls if isinstance(c, Call)]
    return {
        "version": t.version,
        "header": t.header,
        "footer": t.footer,
        "records": t.records,
        "steps": len(t.steps),
        "calls": len(calls),
        "route_rows": sum(len(c.rows) for c in calls),
        "by_phase": by_phase,
        "submitted_h2d_bytes": sum(c.copied_bytes for c in calls),
        "submitted_drive_read_bytes": sum(c.read_bytes for c in calls),
        "measured_bytes_by_class": bytes_by_class,
        "activity_records": len(t.activity),
        "wait_records": len(t.waits),
        "wait_records_lost": sum(w["lost"] for w in t.waits),
        "requests": t.requests,
        "streams": t.streams,
        "kernel_names": t.kernel_names,
        "clocks": t.clocks,
        "notes": t.notes,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["check", "summary", "steps", "timing"])
    ap.add_argument("file")
    ap.add_argument("--json")
    a = ap.parse_args()
    try:
        t = read(a.file)
    except Rejected as why:
        print(f"REJECTED {a.file}: {why}")
        return 1
    if a.command == "check":
        print(f"ACCEPTED {a.file}: {t.records} records, {len(t.steps)} steps, "
              f"{sum(len(c.rows) for c in t.calls if isinstance(c, Call))} route rows")
        return 0
    if a.command == "summary":
        out = summary(t)
    elif a.command == "timing":
        out = timing(t)
    else:
        out = [{"step": s.index, "phase": s.phase, "rows": s.rows, "request": s.request,
                "width": s.width, "proposed": s.proposed, "accepted": s.accepted,
                "committed": s.committed, "emitted": s.emitted, "reasoning": s.reasoning,
                "visible": s.visible, "control": s.control, "calls": len(s.call_list),
                "passes": len(s.passes)} for s in t.steps]
    text = json.dumps(out, indent=1, sort_keys=True)
    if a.json:
        with open(a.json, "w") as f:
            f.write(text + "\n")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
