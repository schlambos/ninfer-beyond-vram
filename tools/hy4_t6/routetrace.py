#!/usr/bin/env python3
"""RouteTrace reader for NInfer: V1 (Mistral 5), V2 (M4 kind 13/14) and V3 (Hy4-Flash, T6 rev 4).

A V3 file (schema kVersion = 4) is accepted only if it is provably complete:
  * 64-byte records, header first with version == 4, footer last with status Complete and zero
    dropped/unwritten records, contiguous record numbers seq == index, CRC-32 on every record.
  * Steps open once and close once with the same phase and row count, contiguous ids 1..S, and
    never overlap; StepBegin.phase is never Unknown.
  * Calls join to steps by explicit `step`, routes join to Calls by explicit `call_id` (unique
    per capture, never per-step index) with matching `step`, and rows form exact 0..T-1 sets
    with top_k distinct in-range expert ids per row. No orphan flags (0x80).
  * Non-sweep (delivery worker) Calls carry handshake `sequence` forming the exact run
    [base_sequence + 1 .. base_sequence + n] with no missing or extra sequences, and group into
    passes of `layers` calls in exact layer order 0..layers-1 with uniform pairs = width*top_k.
  * Sweep Calls (kCallSweep) carry sequence == 0; plans form increasing-layer passes (pass ids
    0..n-1 contiguous) and chunk Calls have pairs == 0, no rows, and (pass, layer) of a plan.
  * Phase pass rules: decode/verify/control have exactly one pass (body pass pairs ==
    width*top_k and width == StepEnd.width); prefill/prompt_tail/branch have >= 1 valid passes;
    warmup has >= 0 valid passes; deferred/idle have no Call records.

Usage:
  routetrace.py check FILE            # exit 0 when accepted, 1 when rejected; prints the reason
  routetrace.py summary FILE [--json OUT]
  routetrace.py steps FILE [--json OUT]
  routetrace.py timing FILE [--json OUT]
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
VERSION = 4

KIND = {"header": 1, "step_begin": 2, "step_end": 3, "call": 4, "route": 5, "activity": 6,
        "wait": 7, "request": 8, "stream": 9, "clock": 10, "footer": 15}
KIND_NAME = {v: k for k, v in KIND.items()}
PHASE = {0: "unknown", 1: "warmup", 2: "prefill", 3: "prompt_tail", 4: "decode", 5: "verify",
         6: "control", 7: "deferred", 8: "idle", 9: "branch"}
PHASE_ID = {v: k for k, v in PHASE.items()}
STRICT_PHASES = {"prefill", "prompt_tail", "decode", "verify", "control", "branch"}
SINGLE_PASS_PHASES = {"decode", "verify", "control"}
MULTI_PASS_PHASES = {"prefill", "prompt_tail", "branch"}
NO_PASS_PHASES = {"idle", "deferred"}
ACTIVITY = {1: "kernel", 2: "wait_kernel", 3: "memcpy_h2d", 4: "memcpy_d2h", 5: "memcpy_d2d",
            6: "memcpy_other", 7: "memset", 8: "wait_ready_kernel", 9: "wave_wait_kernel",
            10: "retire_wait_kernel"}
DOMAIN = {1: "host_steady", 2: "gpu_global", 3: "cupti"}
DOMAIN_ID = {v: k for k, v in DOMAIN.items()}
REQUEST_EVENT = {1: "begin", 2: "finish", 3: "cancel", 4: "fail"}
STATUS = {0: "complete", 1: "dropped", 2: "overflow", 3: "io_error", 4: "aborted"}
CALL_WIDE, CALL_SWEEP, CALL_CPU, CALL_ORPHAN, CALL_CHUNK = 1, 2, 4, 0x80, 8
KERNEL_NAME_STREAM = 0xFFFFFFFF

HDR = struct.Struct("<IIHHHBBQQI16s")
STEP_BEGIN = struct.Struct("<IBBHQQI24s")
STEP_END = struct.Struct("<IBBHQ8H2I12s")
CALL = struct.Struct("<4I2Q10H")
ROUTE = struct.Struct("<IIHH16HHHf")
ACTIVITY_S = struct.Struct("<B3sIIIQQQQI")
WAIT = struct.Struct("<IIHBBIQQ20s")
REQUEST_S = struct.Struct("<QBBHIIIIQ16s")
STREAM = struct.Struct("<II44s")
CLOCK = struct.Struct("<QQQQ20s")
FOOTER = struct.Struct("<B3sIQQQQ12s")
for _s in (HDR, STEP_BEGIN, STEP_END, CALL, ROUTE, ACTIVITY_S, WAIT, REQUEST_S, STREAM, CLOCK,
           FOOTER):
    assert _s.size == PAYLOAD, (_s.format, _s.size)


class Rejected(Exception):
    pass


def fnv1a32(name: str) -> int:
    h = 2166136261
    for ch in name.encode():
        h = ((h ^ ch) * 16777619) & 0xFFFFFFFF
    return h


def _u16_mask(mask: int, bits: int) -> int:
    return mask & ((1 << bits) - 1)


# Canonical kernel-name table, mirrored from route_trace_format.h classify_wait_kernel_name().
def classify_wait_kernel_name(name: str | None) -> str | None:
    """Returns 'ready', 'wave', 'retire' or None. Retire/release waits are never readiness."""
    if not name:
        return None
    if "retire_wave" in name or "retire_request" in name:
        return "retire"
    if "wait_wave" in name:
        return "wave"
    if "wait_ready_phase" in name or "wait_published" in name or "wait_phase" in name:
        return "ready"
    return None


@dataclass
class Call:
    step: int
    call_id: int
    sequence: int
    layer: int
    pairs: int
    routes: int
    hits: int
    ram: int
    file: int
    la_gpu: int
    la_nvme: int
    slots: int
    service_us: int
    copied_bytes: int
    read_bytes: int
    pass_index: int
    flags: int
    rows: dict = field(default_factory=dict)  # row -> (ids, hit_mask, file_mask, ratio)

    @property
    def service_ns(self) -> int:
        return self.service_us * 1000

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
    base_sequence: int = 0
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
    body_passes: list = field(default_factory=list)   # list of (pass_width, [calls])
    sweep_passes: list = field(default_factory=list)  # list of (plan_width, [plan calls])

    @property
    def passes(self) -> list:
        """Route-bearing pass call lists (body passes and sweep plan passes)."""
        return [c for _, c in self.body_passes] + [c for _, c in self.sweep_passes]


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
        self.version: int = VERSION
        self.notes: list = []

    def wait_intervals(self):
        return [(a["start"], a["end"]) for a in self.activity
                if activity_wait_kind(a, self) is not None]

    def busy_intervals(self):
        return [(a["start"], a["end"]) for a in self.activity]

    def step_window(self, step):
        return (step.t_begin, step.t_end)


def union(intervals):
    out = []
    for a, b in sorted(intervals):
        if b <= a:
            continue
        if out and a <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], b))
        else:
            out.append((a, b))
    return out


def total(intervals):
    return sum(b - a for a, b in union(intervals))


def intersect(x, y):
    """Total length of the intersection of two interval sets (union of each first)."""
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


# ---------------------------------------------------------------------------------------------
class ClockMap:
    """Calibration between CUPTI reference time and HostSteady from Kind::Clock brackets.

    Bracket layout in ClockPayload: (ref_before, host_before, ref_after, host_after) taken as:
        r0 = ref_clock(); h0 = steady(); h1 = steady(); r1 = ref_clock()
    True offset (ref - host) lies in [r0 - h1, r1 - h0]; its midpoint is (y_mid - x_mid) with
    half-width u = ((r1 - r0) + (h1 - h0)) / 2. Conversion between host_steady and cupti uses
    piecewise-linear interpolation on bracket midpoints (end-segment slope for extrapolation)
    and reports a rigorous uncertainty bound per value. Raw timestamps of different domains
    are never compared or subtracted without conversion.
    """

    def __init__(self, trace: Trace) -> None:
        self.ref_domain = trace.header.get("clock", "cupti")
        self.points = []  # (x_host_mid, y_ref_mid, u_half)
        for c in trace.clocks:
            r0, h0, r1, h1 = c["ref_before"], c["host_before"], c["ref_after"], c["host_after"]
            if r1 < r0 or h1 < h0 or r0 == 0:
                continue
            x = 0.5 * (h0 + h1)
            y = 0.5 * (r0 + r1)
            u = 0.5 * ((r1 - r0) + (h1 - h0)) + 1.0
            self.points.append((x, y, u))
        self.points.sort(key=lambda p: p[0])
        self.calibrated = bool(self.points) or self.ref_domain in ("cupti", "host_steady")
        # Global affine fit summary (informational; conversion uses piecewise-linear above).
        self.offset_ns = 0.0
        self.drift_ppm = 0.0
        self.max_bracket_uncertainty_ns = 0.0
        if self.points:
            n = len(self.points)
            mx = sum(p[0] for p in self.points) / n
            my = sum(p[1] for p in self.points) / n
            var = sum((p[0] - mx) ** 2 for p in self.points)
            cov = sum((p[0] - mx) * (p[1] - my) for p in self.points)
            scale = (cov / var) if var > 0 else 1.0
            self.offset_ns = my - scale * mx
            self.drift_ppm = (scale - 1.0) * 1e6
            self.max_bracket_uncertainty_ns = max(p[2] for p in self.points)

    def summary(self) -> dict:
        return {
            "reference_domain": self.ref_domain,
            "samples": len(self.points),
            "offset_ns": self.offset_ns,
            "drift_ppm": self.drift_ppm,
            "max_bracket_uncertainty_ns": self.max_bracket_uncertainty_ns,
            "method": "piecewise-linear bracket midpoints with bracket half-width uncertainty",
        }

    def convert(self, domain: str, value: int):
        """Returns (value_in_ref_domain, uncertainty_ns) or (None, None) if uncalibrated."""
        if domain == self.ref_domain:
            return float(value), 0.0
        if domain != "host_steady":
            # gpu_global (%globaltimer) has no Kind::Clock bracket: never equate raw values.
            return None, None
        if self.ref_domain != "cupti":
            return None, None
        pts = self.points
        if not pts:
            return None, None
        if len(pts) == 1:
            x, y, u = pts[0]
            return value + (y - x), u + 2.0
        if value <= pts[0][0]:
            x0, y0, u0 = pts[0]
            x1, y1, u1 = pts[1]
            slope = (y1 - y0) / (x1 - x0) if x1 > x0 else 1.0
            extra = abs(value - x0) * (u0 + u1) / max(x1 - x0, 1.0)
            return y0 + slope * (value - x0), max(u0, 2.0 * u0) + extra + 1.0
        if value >= pts[-1][0]:
            x0, y0, u0 = pts[-2]
            x1, y1, u1 = pts[-1]
            slope = (y1 - y0) / (x1 - x0) if x1 > x0 else 1.0
            extra = abs(value - x1) * (u0 + u1) / max(x1 - x0, 1.0)
            return y1 + slope * (value - x1), max(u1, 2.0 * u1) + extra + 1.0
        for i in range(len(pts) - 1):
            x0, y0, u0 = pts[i]
            x1, y1, u1 = pts[i + 1]
            if x0 <= value <= x1:
                if x1 == x0:
                    return 0.5 * (y0 + y1), max(u0, u1) + 1.0
                w = (value - x0) / (x1 - x0)
                return y0 + w * (y1 - y0), w * u0 + (1.0 - w) * u1 + 1.0
        return None, None

    def interval_to_ref(self, domain: str, a: int, b: int):
        if domain == self.ref_domain:
            return float(a), float(b), 0.0
        ca, ua = self.convert(domain, a)
        cb, ub = self.convert(domain, b)
        if ca is None or cb is None:
            return None, None, None
        u = max(ua or 0.0, ub or 0.0)
        lo, hi = min(ca, cb), max(ca, cb)
        return max(0.0, lo - u), hi + u, u  # conservative outer envelope for window overlap


def activity_wait_kind(a: dict, t: Trace) -> str | None:
    """Explicit wait kind of an Activity record: 'ready', 'wave', 'retire' or None (non-wait)."""
    name_hash = a.get("name_hash", 0)
    if name_hash and name_hash in t.kernel_names:
        named = classify_wait_kernel_name(t.kernel_names[name_hash])
        if named is not None:
            return named
        # StreamPayload.name is a 44-byte C string. For a possibly truncated name
        # trust the producer class computed from the complete CUPTI symbol. A complete
        # non-wait name still overrides a legacy flag.
        if len(t.kernel_names[name_hash].encode()) < 43 and a.get("cls") in (
                "kernel", "wait_kernel", "wait_ready_kernel", "wave_wait_kernel"):
            return None
    cls = a.get("cls")
    if cls in ("wait_kernel", "wait_ready_kernel"):
        return "ready"
    if cls == "wave_wait_kernel":
        return "wave"
    if cls == "retire_wait_kernel":
        return "retire"
    return None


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
    raw_calls = []
    raw_routes = []
    raw_waits = []
    footer_index = None
    seen_footer = False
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
        if seen_footer:
            raise Rejected(f"record {i}: record after the footer")
        payload = rec[8:60]
        if i == 0 and kind != KIND["header"]:
            raise Rejected("first record is not the header")
        if kind == KIND["header"]:
            if i != 0:
                raise Rejected("a second header")
            (version, rbytes, top_k, layers, experts, clock, cupti, start, limit, pid,
             _) = HDR.unpack(payload)
            if version != VERSION or rbytes != RECORD:
                raise Rejected(f"unsupported version {version} / record size {rbytes} "
                               f"(expected V3 schema {VERSION})")
            if not 1 <= top_k <= MAX_IDS or experts == 0:
                raise Rejected(f"header top_k {top_k}, experts {experts}")
            t.header = {"version": version, "top_k": top_k, "layers": layers, "experts": experts,
                        "clock": DOMAIN.get(clock, clock), "clock_id": clock,
                        "cupti": bool(cupti), "start_ns": start,
                        "limit_bytes": limit, "pid": pid}
            t.version = version
        elif kind == KIND["step_begin"]:
            if open_step is not None:
                raise Rejected(f"record {i}: step {open_step.index} was left open")
            step, phase, rows, width, request, t_ns, base_seq, _ = STEP_BEGIN.unpack(payload)
            if step != last_step + 1:
                raise Rejected(f"record {i}: step {step} does not follow {last_step}")
            if phase not in PHASE or phase == 0:
                raise Rejected(f"record {i}: unknown or unresolved phase {phase}")
            last_step = step
            open_step = Step(step, PHASE[phase], rows, request, t_ns, base_sequence=base_seq,
                             width=width)
            t.steps.append(open_step)
        elif kind == KIND["step_end"]:
            if open_step is None:
                raise Rejected(f"record {i}: step end without an open step")
            (step, phase, rows, width, t_ns, proposed, accepted, committed, emitted, reasoning,
             visible, control, calls, minflt, majflt, _) = STEP_END.unpack(payload)
            if step != open_step.index or PHASE.get(phase) != open_step.phase:
                raise Rejected(f"record {i}: step end does not match the open step")
            if rows != open_step.rows:
                raise Rejected(f"record {i}: step row count changed")
            open_step.t_end = t_ns
            open_step.width = width
            open_step.proposed, open_step.accepted = proposed, accepted
            open_step.committed, open_step.emitted = committed, emitted
            open_step.reasoning, open_step.visible, open_step.control = reasoning, visible, control
            open_step.calls, open_step.minflt, open_step.majflt = calls, minflt, majflt
            open_step.no_forward = bool(flags & 1)
            open_step = None
        elif kind == KIND["call"]:
            (step, call_id, sequence, service_us, copied, read, layer, pairs, routes, hits,
             ram, file_, la_gpu, la_nvme, pass_idx, slots) = CALL.unpack(payload)
            # Large sweep plans: pair count bits 16..18 occupy call flag bits 4..6.
            pairs |= (flags & 0x70) << 12
            if flags & CALL_ORPHAN:
                raise Rejected(f"record {i}: orphan call (flag 0x80, outside a matched step)")
            raw_calls.append(Call(step, call_id, sequence, layer, pairs, routes, hits, ram,
                                  file_, la_gpu, la_nvme, slots, service_us, copied, read,
                                  pass_idx, flags))
        elif kind == KIND["route"]:
            step, call_id, row, count, *rest = ROUTE.unpack(payload)
            ids = rest[:MAX_IDS]
            hit_mask, file_mask, ratio = rest[MAX_IDS], rest[MAX_IDS + 1], rest[MAX_IDS + 2]
            if flags & 0x80:
                raise Rejected(f"record {i}: route arrived with no matching call (flag 0x80)")
            if count != t.header["top_k"]:
                raise Rejected(f"record {i}: {count} ids, the header says top_k {t.header['top_k']}")
            used = ids[:count]
            if any(e >= t.header["experts"] for e in used):
                raise Rejected(f"record {i}: expert id outside 0..{t.header['experts'] - 1}")
            if len(set(used)) != count:
                raise Rejected(f"record {i}: an expert appears twice in one row")
            if _u16_mask(hit_mask, count) != hit_mask or _u16_mask(file_mask, count) != file_mask:
                raise Rejected(f"record {i}: mask bits outside the row")
            raw_routes.append((i, step, call_id, row, tuple(used), hit_mask, file_mask, ratio))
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
                raise Rejected(f"record {i}: orphan wait arrived with no matching step")
            if domain not in DOMAIN:
                raise Rejected(f"record {i}: unknown wait domain {domain}")
            if exit_ < enter:
                raise Rejected(f"record {i}: wait exit before enter")
            raw_waits.append({"step": step, "sequence": sequence, "layer": layer,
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
            ref_before, host_before, ref_after, host_after, _ = CLOCK.unpack(payload)
            if ref_before > ref_after or host_before > host_after:
                raise Rejected(f"record {i}: clock bracket inverted")
            t.clocks.append({"ref_before": ref_before, "host_before": host_before,
                             "ref_after": ref_after, "host_after": host_after,
                             # convenience aliases
                             "cupti_before": ref_before, "cupti_after": ref_after,
                             "host_steady": host_before, "host_steady_after": host_after})
        elif kind == KIND["footer"]:
            if i != n - 1:
                raise Rejected(f"record {i}: footer is not the last record")
            footer_index = i
            seen_footer = True
            status, _, records, dropped, nbytes, steps, routes, _ = FOOTER.unpack(payload)
            t.footer = {"status": STATUS.get(status, status), "status_id": status,
                        "records": records, "cupti_dropped": dropped, "bytes": nbytes,
                        "steps": steps, "routes": routes}
    if footer_index is None:
        raise Rejected("no footer: the capture was truncated")
    if open_step is not None:
        raise Rejected(f"step {open_step.index} was left open")
    f = t.footer
    if f["status"] != "complete":
        raise Rejected(f"footer status {f['status']} ({f['cupti_dropped']} records lost)")
    if f["cupti_dropped"]:
        raise Rejected(f"footer reports {f['cupti_dropped']} dropped/unwritten records")
    if f["records"] != footer_index:
        raise Rejected(f"footer counts {f['records']} records, the file holds {footer_index}")
    if f["bytes"] != footer_index * RECORD:
        raise Rejected("footer byte count does not match the file")
    if f["steps"] != len(t.steps):
        raise Rejected(f"footer counts {f['steps']} steps, the file holds {len(t.steps)}")
    if f["routes"] != len(raw_routes):
        raise Rejected("footer route count does not match the route records")
    if t.steps and t.header.get("layers", 0) == 0:
        t.notes.append("header carries no layer count: pass layer order is not checked")

    _join_and_validate(t, raw_calls, raw_routes, raw_waits)
    return t


def _join_and_validate(t: Trace, raw_calls, raw_routes, raw_waits) -> None:
    step_by_id = {s.index: s for s in t.steps}
    call_by_id = {}
    for c in raw_calls:
        if c.step not in step_by_id or c.step == 0:
            raise Rejected(f"call {c.call_id} of step {c.step} has no matching step (outside a "
                           "traced step)")
        if c.call_id in call_by_id:
            raise Rejected(f"duplicate call id {c.call_id}")
        if t.header["layers"] and c.layer >= t.header["layers"]:
            raise Rejected(f"call {c.call_id} layer {c.layer} is outside the "
                           f"{t.header['layers']} MoE layers")
        if c.chunk and (not c.sweep):
            raise Rejected(f"chunk call {c.call_id} lacks the sweep flag")
        if not c.sweep and c.sequence == 0:
            raise Rejected(f"non-sweep call {c.call_id} carries sequence 0 (no handshake sequence)")
        if c.sweep and c.sequence != 0:
            raise Rejected(f"sweep call {c.call_id} carries nonzero handshake sequence {c.sequence}")
        call_by_id[c.call_id] = c
        step_by_id[c.step].call_list.append(c)
        t.calls.append(c)

    for rec_i, step, call_id, row, ids, hit_mask, file_mask, ratio in raw_routes:
        c = call_by_id.get(call_id)
        if c is None:
            raise Rejected(f"record {rec_i}: route row for unknown call id {call_id} "
                           "(call has no call record)")
        if step != c.step:
            raise Rejected(f"record {rec_i}: route of step {step} does not match its call's "
                           f"step {c.step}")
        if row in c.rows:
            raise Rejected(f"record {rec_i}: row {row} of call {call_id} twice")
        c.rows[row] = (ids, hit_mask, file_mask, ratio)

    for w in raw_waits:
        if w["step"] not in step_by_id or w["step"] == 0:
            raise Rejected(f"wait of step {w['step']} outside a traced step")
    t.waits.extend(raw_waits)

    if sum(s.calls for s in t.steps) != len(t.calls):
        raise Rejected(f"steps' call counts sum to {sum(s.calls for s in t.steps)}, "
                       f"file holds {len(t.calls)} Call records")

    for s in t.steps:
        _check_step(s, t.header)


def _check_step(step: Step, header: dict) -> None:
    top_k = header["top_k"]
    layers = header["layers"]
    if step.calls != len(step.call_list):
        raise Rejected(f"step {step.index} holds {len(step.call_list)} calls, its end record "
                       f"says {step.calls}")

    body_calls = [c for c in step.call_list if not c.sweep and not c.chunk]
    sweep_plans = [c for c in step.call_list if c.sweep and not c.chunk]
    sweep_chunks = [c for c in step.call_list if c.chunk]

    for c in step.call_list:
        if c.chunk:
            if c.rows or c.pairs != 0:
                raise Rejected(f"chunk call {c.call_id} carries route rows or nonzero pairs")
            continue
        rows_count = len(c.rows)
        if c.pairs % top_k != 0 or rows_count * top_k != c.pairs or rows_count == 0:
            raise Rejected(f"call {c.call_id} of step {step.index} holds {rows_count} rows x "
                           f"{top_k} ids, its record says {c.pairs} pairs")
        max_row = c.pairs // top_k
        if any(r < 0 or r >= max_row for r in c.rows):
            raise Rejected(f"call {c.call_id} of step {step.index} has a route row index out of "
                           f"range 0..{max_row - 1}")
        distinct, resident = set(), set()
        for row, (ids, hit_mask, _, _) in c.rows.items():
            for j, e in enumerate(ids):
                distinct.add(e)
                if hit_mask >> j & 1:
                    resident.add(e)
        if c.routes and c.routes != len(distinct):
            raise Rejected(f"call {c.call_id} of step {step.index} routes {len(distinct)} "
                           f"distinct experts, its record says {c.routes}")
        if c.hits and c.hits != len(resident):
            raise Rejected(f"call {c.call_id} of step {step.index} hits {len(resident)} "
                           f"resident experts, its record says {c.hits}")
        if c.hits + c.ram + c.file > c.routes:
            raise Rejected(f"call {c.call_id} of step {step.index} counts more hits and misses "
                           "than routes")

    # Body (non-sweep serve()) passes: sequence must be exactly base_sequence+1..base+n in
    # pass order. Sort by sequence so worker arrival timing never determines pass order.
    body_sorted = sorted(body_calls, key=lambda c: c.sequence)
    for j, c in enumerate(body_sorted):
        expected = step.base_sequence + j + 1
        if c.sequence != expected:
            raise Rejected(f"step {step.index} delivery sequence {c.sequence} at position {j + 1} "
                           f"does not match expected sequence {expected} (missing delivery "
                           f"sequence or wrong step attribution)")
    if layers:
        if len(body_sorted) % layers != 0:
            raise Rejected(f"step {step.index} has {len(body_sorted)} body calls, not a whole "
                           f"number of {layers}-layer passes (incomplete pass)")
        for p in range(len(body_sorted) // layers):
            group = body_sorted[p * layers:(p + 1) * layers]
            pass_id = p
            if any(c.pass_index != pass_id for c in group):
                raise Rejected(f"step {step.index} pass {pass_id} has mismatched call pass index")
            if [c.layer for c in group] != list(range(layers)):
                raise Rejected(f"step {step.index} has a pass over layers "
                               f"{[c.layer for c in group]}, not {layers} layers once in order")
            pairs_set = {c.pairs for c in group}
            if len(pairs_set) != 1:
                raise Rejected(f"step {step.index} pass {pass_id} has non-uniform pair counts "
                               f"{sorted(pairs_set)}")
            pairs = group[0].pairs
            pass_width = pairs // top_k
            if pass_width == 0:
                raise Rejected(f"step {step.index} pass {pass_id} has zero width")
            step.body_passes.append((pass_width, group))

    # Sweep passes grouped by explicit pass index (assigned on host thread in plan order).
    plans_by_pass = {}
    for c in sweep_plans:
        plans_by_pass.setdefault(c.pass_index, []).append(c)
    if sorted(plans_by_pass) != list(range(len(plans_by_pass))):
        raise Rejected(f"step {step.index} sweep pass indices {sorted(plans_by_pass)} are not "
                       f"contiguous from 0")
    pass_layers = {}
    for pass_id in sorted(plans_by_pass):
        plans = sorted(plans_by_pass[pass_id], key=lambda c: c.call_id)
        lseq = [c.layer for c in plans]
        if not lseq or any(lseq[i] >= lseq[i + 1] for i in range(len(lseq) - 1)):
            raise Rejected(f"step {step.index} sweep pass {pass_id} layers {lseq} are not "
                           "strictly increasing within one layer pass")
        if layers and lseq[-1] >= layers:
            raise Rejected(f"step {step.index} sweep pass {pass_id} layer {lseq[-1]} outside "
                           f"0..{layers - 1}")
        pass_layers[pass_id] = set(lseq)
        plan_width = plans[0].pairs // top_k
        step.sweep_passes.append((plan_width, plans))
    for c in sweep_chunks:
        if c.pass_index not in pass_layers or c.layer not in pass_layers[c.pass_index]:
            raise Rejected(f"sweep chunk call {c.call_id} (pass {c.pass_index}, layer {c.layer}) "
                           "does not belong to any sweep plan of that pass and layer")

    total_passes = len(step.body_passes) + len(step.sweep_passes)
    if step.no_forward and step.phase in STRICT_PHASES:
        raise Rejected(f"step {step.index} ({step.phase}) ran no forward")
    if step.phase in MULTI_PASS_PHASES:
        if total_passes < 1:
            raise Rejected(f"step {step.index} ({step.phase}) ran no forward / has 0 passes")
    elif step.phase in SINGLE_PASS_PHASES:
        if total_passes != 1:
            raise Rejected(f"step {step.index} ({step.phase}) has {total_passes} passes, a step "
                           "of one sequence runs one forward pass")
        if step.body_passes:
            pass_width = step.body_passes[0][0]
            if step.width != pass_width:
                raise Rejected(f"step {step.index} ({step.phase}) width {step.width} does not "
                               f"match single pass width {pass_width}")
            if step.body_passes[0][1][0].pairs != step.width * top_k:
                raise Rejected(f"step {step.index} ran "
                               f"{step.body_passes[0][1][0].pairs} pairs, its width "
                               f"{step.width} x {top_k} ids")
        elif step.sweep_passes and step.width:
            if step.sweep_passes[0][0] != step.width:
                raise Rejected(f"step {step.index} ({step.phase}) sweep pass width "
                               f"{step.sweep_passes[0][0]} does not match width {step.width}")
    elif step.phase == "warmup":
        pass  # 0 or more valid passes already validated
    elif step.phase in NO_PASS_PHASES:
        if total_passes or step.call_list:
            raise Rejected(f"step {step.index} ({step.phase}) has route passes or call records")
    else:
        raise Rejected(f"step {step.index} has unexpected phase {step.phase}")


# ------------------------------------------------------------------------------------------------
def read_legacy(data: bytes) -> Trace:
    """V1/V2: 24-byte activity records and 64-byte step/route records, no header, no CRC."""
    t = Trace()
    t.version = 1
    pos = 0
    heads = {}
    complete = False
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
def timing(t: Trace) -> list:
    """CUPTI-domain GPU intervals and waits per step (V3 only; legacy steps lack CUPTI identity).

    Window semantics (explicit, never host-enqueue-as-GPU-idle):
      * wall_span_ns / host_enqueue_ns: s.t_end - s.t_begin (host wall window bracketing the
        engine step in the header's clock domain, converted to Cupti via Kind::Clock when the
        header clock is host_steady). StepEnd is emitted after the engine's compute-stream
        catch-up barrier, so the window encloses the step's GPU execution on the stream.
      * measurement_window_ns: width of that CUPTI-domain window [w0, w1] (plus outer bracket
        uncertainty window_uncertainty_ns reported separately).
      * All intervals below are CUPTI activity intervals clipped to [w0, w1] (cross-stream
        overlap is measured on GPU timestamps via interval union/intersection).
      * gpu_busy_ns: union of NON-WAIT GPU work (kernels + memcpy + memset). Spin-wait kernels
        are occupancy, not useful compute work, and are reported separately.
      * gpu_active_union_ns: union of ALL GPU activity (non-wait work + all wait kernels).
      * gpu_idle_ns: measurement_window_ns - gpu_active_union_ns -> whole-GPU idle inside the
        measurement window (never computed from host enqueue gaps without activity overlap).
      * gpu_span_ns: (last non-wait GPU end - first non-wait GPU start) inside the window
        (0 when no non-wait GPU activity was reported).
      * Readiness waits: 'ready' (wait_phase, wait_ready_phase, wait_published*) and 'wave'
        (T2 wait_wave*) are reported together as wait_kernel_ns and separately as ready_wait_ns
        and wave_wait_ns. Retire/release waits (retire_request, retire_wave*) are NEVER folded
        into readiness waits; they appear as retire_wait_ns / retire_wait_exposed_ns /
        retire_wait_overlapped_ns.
      * t.waits: HostSteady wait records are converted to CUPTI domain via ClockMap with outer
        uncertainty envelopes and reported separately as eager host-wait measures (never added
        into GPU kernel busy). GpuGlobal waits have no Kind::Clock bracket and are reported in
        their native domain only (device_global_wait_raw_ns), never mixed into CUPTI intervals.
      * graph_* fields report CUPTI graph-attributed activity and whether graph wait intervals
        were observed; if CUPTI omits graph kernels on this driver graph_wait_observed is False
        and a note says so rather than claiming measured zero wait.
    """
    if t.version == 1:
        raise Rejected("timing() requires a V3 trace")
    cm = ClockMap(t)
    header_clock = t.header.get("clock", "cupti")
    out = []
    for s in t.steps:
        if s.t_end <= s.t_begin:
            continue
        if header_clock == "cupti":
            lo, hi, wu = float(s.t_begin), float(s.t_end), 0.0
        else:
            lo, hi, wu = cm.interval_to_ref(header_clock, s.t_begin, s.t_end)
            if lo is None:
                lo, hi, wu = float(s.t_begin), float(s.t_end), None
        w0i, w1i = int(lo), int(hi)
        window = (w0i, w1i)
        wall_ns = s.t_end - s.t_begin

        non_wait, ready, wave, retire = [], [], [], []
        graph_act = 0
        graph_waits = 0
        for a in t.activity:
            if a["end"] <= w0i or a["start"] >= w1i:
                continue
            if a.get("graph", 0):
                graph_act += 1
            iv = within(window, [(a["start"], a["end"])])
            wk = activity_wait_kind(a, t)
            if wk == "ready":
                ready.extend(iv)
                if a.get("graph", 0):
                    graph_waits += 1
            elif wk == "wave":
                wave.extend(iv)
                if a.get("graph", 0):
                    graph_waits += 1
            elif wk == "retire":
                retire.extend(iv)
                if a.get("graph", 0):
                    graph_waits += 1
            else:
                non_wait.extend(iv)

        non_wait_u = union(non_wait)
        ready_u = union(ready)
        wave_u = union(wave)
        readiness_u = union(ready + wave)
        retire_u = union(retire)
        all_gpu_u = union(non_wait + ready + wave + retire)

        non_wait_busy = total(non_wait_u)
        ready_ns = total(ready_u)
        wave_ns = total(wave_u)
        readiness_ns = total(readiness_u)
        retire_ns = total(retire_u)
        all_active_ns = total(all_gpu_u)
        non_wait_span = (non_wait_u[-1][1] - non_wait_u[0][0]) if non_wait_u else 0
        measure_ns = max(0, w1i - w0i)

        # HostSteady eager host Wait records converted to CUPTI via calibration brackets.
        host_wait_clipped = []
        host_wait_raw = 0
        host_wait_count = 0
        cupti_wait_clipped = []
        cupti_wait_raw = 0
        dev_global_raw = 0
        dev_global_count = 0
        waits_lost = 0
        for w in t.waits:
            if w["step"] != s.index:
                continue
            waits_lost += w["lost"]
            dur = w["exit"] - w["enter"]
            if w["domain"] == "host_steady":
                host_wait_raw += dur
                host_wait_count += 1
                a0, b0, _u = cm.interval_to_ref("host_steady", w["enter"], w["exit"])
                if a0 is not None:
                    host_wait_clipped.extend(within(window, [(int(a0), int(b0) + 1)]))
            elif w["domain"] == "cupti":
                cupti_wait_raw += dur
                cupti_wait_clipped.extend(within(window, [(w["enter"], w["exit"])]))
            elif w["domain"] == "gpu_global":
                dev_global_raw += dur
                dev_global_count += 1

        host_wait_ns = total(host_wait_clipped)
        host_wait_overlap = intersect(host_wait_clipped, non_wait_u)
        cupti_wait_ns = total(cupti_wait_clipped)

        graph_observed = graph_act > 0 or graph_waits > 0
        row = {
            "step": s.index, "phase": s.phase,
            "wall_span_ns": wall_ns,
            "host_enqueue_ns": wall_ns,
            "host_window_semantics": "host step wall timestamps (StepEnd after stream catch-up), "
                                     "not pure CPU enqueue time and not used for gpu_idle_ns",
            "measurement_window_ns": measure_ns,
            "window_domain": "cupti",
            "window_uncertainty_ns": wu if wu is not None else 0.0,
            "window_uncertain": wu is None,
            "gpu_span_ns": non_wait_span,
            "gpu_busy_ns": non_wait_busy,
            "gpu_active_union_ns": all_active_ns,
            "gpu_idle_ns": max(0, measure_ns - all_active_ns),
            "wait_kernel_ns": readiness_ns,
            "ready_wait_ns": ready_ns,
            "wave_wait_ns": wave_ns,
            "wait_exposed_ns": readiness_ns - intersect(readiness_u, non_wait_u),
            "wait_overlapped_ns": intersect(readiness_u, non_wait_u),
            "ready_wait_exposed_ns": ready_ns - intersect(ready_u, non_wait_u),
            "ready_wait_overlapped_ns": intersect(ready_u, non_wait_u),
            "wave_wait_exposed_ns": wave_ns - intersect(wave_u, non_wait_u),
            "retire_wait_ns": retire_ns,
            "retire_wait_exposed_ns": retire_ns - intersect(retire_u, non_wait_u),
            "retire_wait_overlapped_ns": intersect(retire_u, non_wait_u),
            "wait_kernel_intervals": len(union(ready + wave)),
            "eager_host_wait_records": host_wait_count,
            "eager_host_wait_raw_ns": host_wait_raw,
            "eager_host_wait_in_window_ns": host_wait_ns,
            "eager_host_wait_exposed_ns": host_wait_ns - host_wait_overlap,
            "cupti_wait_record_ns": cupti_wait_raw,
            "cupti_wait_record_in_window_ns": cupti_wait_ns,
            "device_global_wait_records": dev_global_count,
            "device_global_wait_raw_ns": dev_global_raw,
            "device_global_domain_note": "gpu_global (%globaltimer) reported in native domain; "
                                         "no Kind::Clock globaltimer bracket to mix into CUPTI",
            "wait_records_lost": waits_lost,
            "graph_activity_records": graph_act,
            "graph_wait_intervals": graph_waits,
            "graph_wait_observed": graph_observed,
            "graph_wait_note": (None if graph_observed else
                                "no graph-attributed wait or activity in window; CUPTI on this "
                                "driver may omit graph-launched kernels — 0 is not claimed as "
                                "measured graph wait"),
            "clock_calibrated": (header_clock == "cupti" or bool(cm.points)),
            "clock_offset_ns": cm.offset_ns if cm.points else None,
            "clock_drift_ppm": cm.drift_ppm if cm.points else None,
            "clock_uncertainty_ns": cm.max_bracket_uncertainty_ns if cm.points else None,
            "route_calls": len([c for c in s.call_list if c.route_bearing]),
        }
        out.append(row)
    return out


def summary(t: Trace) -> dict:
    by_phase = {}
    for s in t.steps:
        if not isinstance(s, Step):
            continue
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
    cm = ClockMap(t) if t.version != 1 else None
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
        "clock_calibration": cm.summary() if cm is not None else None,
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
        if t.version == 1:
            out = [{"step": s["index"], "begin": s["begin"], "end": s["end"]} for s in t.steps]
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
