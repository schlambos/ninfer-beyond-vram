#!/usr/bin/env python3
"""Single-pass NemoChonk Nano 95B-A7B Unbound dense6 converter (no hardcoded host paths).

Mathematically equivalent to AW2's two-step recipe:
  1) scripts/aw2-nemochonk/ninfer-lab/models/stq/make_unbound_stq3.py
  2) scripts/aw2-nemochonk/nemochonk-opt/stq-frontier/mix.py dense6:28

Because dense6:28 replaces all 28 MoE layers' w1/w2 with Unbound's MXFP4 experts verbatim,
this writes the exact 1,435-object dense6 v4 artifact in a single pass without creating an
intermediate 36 GiB copy or re-encoding 2,333 experts that dense6:28 immediately replaces.
Every entry in unbound_changes.json["matrices"] (including the 26 FP32 router_biases) and
all 321 text stq5_row_bf16 dense/head matrices are copied or re-encoded from Unbound directly.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import os
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from orbitquant.codebooks.stq import decode_stq  # noqa: E402
from orbitquant.trellis import encode_stq  # noqa: E402
from tools.artifact.formats import TRELLIS_FORMATS, get_format  # noqa: E402
from tools.artifact.layouts import trellis_tiles_geometry  # noqa: E402
from tools.artifact.pack import ArtifactWriter, _digest, _spec  # noqa: E402
from tools.artifact.reader import Artifact  # noqa: E402
from tools.convert import coded_bf16  # noqa: E402
from tools.convert.gguf_blocks import dequantize_mxfp4  # noqa: E402
from tools.convert.orbitquant import _rotated  # noqa: E402

DEV = torch.device("cuda")


class Art:
    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.a = Artifact.open(str(self.path))
        self.fd = os.open(str(self.path), os.O_RDONLY)
        self.obj = {o.id: o for o in self.a.directory.objects}
        self.b = self.a.directory.bindings
        self.uses = {u["parameter"]: u for u in self.a.directory.uses}

    def raw(self, oid: int, off: int, n: int) -> bytes:
        o = self.obj[oid]
        return os.pread(self.fd, n, self.a.payload_offset + o.offset + off)

    def close(self) -> None:
        os.close(self.fd)


def unbound_rows(U: Art, name: str, r0: int, r1: int) -> torch.Tensor:
    """FP32 rows [r0, r1) of Unbound's matrix `name`."""
    o = U.obj[U.b[name]["object"]]
    n, k = o.shape
    if o.format == "gguf_mxfp4":
        rb = k // 32 * 17
        blk = np.frombuffer(U.raw(o.id, r0 * rb, (r1 - r0) * rb), np.uint8).reshape(r1 - r0, rb)
        return torch.from_numpy(dequantize_mxfp4(blk).astype(np.float32))
    if o.format == "bf16":
        w = np.frombuffer(U.raw(o.id, r0 * k * 2, (r1 - r0) * k * 2), "<u2").reshape(r1 - r0, k)
    elif o.format.startswith("bf16_c"):
        spec = get_format(o.format)
        per_row = o.bytes // n
        enc = np.frombuffer(U.raw(o.id, r0 * per_row, (r1 - r0) * per_row), np.uint8).reshape(r1 - r0, per_row)
        w = coded_bf16.decode(enc, spec)
    else:
        raise ValueError(f"Unsupported Unbound source format for {name}: {o.format}")
    return torch.from_numpy((w.astype(np.uint32) << 16).view(np.float32).copy())


def basis(S: Art, name: str) -> tuple[torch.Tensor, torch.Tensor]:
    aux = S.uses[name]["auxiliaries"]
    out = []
    for role, dt in (("rpbh_permutation", "<i4"), ("rpbh_signs", "i1")):
        o = S.obj[aux[role]["object"]]
        out.append(torch.from_numpy(np.frombuffer(S.raw(o.id, 0, o.bytes), dt).reshape(o.shape).copy()).to(DEV))
    return out[0].long(), out[1]


def bits_of(fmt: str) -> int | float:
    b = TRELLIS_FORMATS[fmt].rate / 16
    return int(b) if b == int(b) else b


@torch.no_grad()
def encode_absmax(rows: torch.Tensor, perm: torch.Tensor, signs: torch.Tensor, bits: int | float):
    """Exact stq_absmax matching tools/convert/orbitquant.py and AW2 patchlib3.py."""
    k = rows.shape[1]
    rot = _rotated(rows.to(DEV, torch.float32), perm, signs)
    scale = rot.norm(dim=1).clamp_min(1e-10) * (k**-0.5)
    tiles = encode_stq(rot / scale[:, None], bits=bits)
    codes = decode_stq(tiles, bits=bits, out_features=rot.shape[0], in_features=k).to(torch.float32)
    energy = (codes * codes).sum(1)
    fit = (codes * rot).sum(1) / energy.clamp_min(1e-10)
    norms = (torch.where(fit > 0, fit, scale) * (k**0.5)).to(torch.bfloat16)
    rel_err = ((codes * norms.float()[:, None] * (k**-0.5) - rot) ** 2).sum().item() / (rot**2).sum().item()
    return tiles, norms, rel_err


def stream_stq_rows(S: Art, U: Art, name: str, target_fmt: str, bits: int | float):
    o = U.obj[U.b[name]["object"]]
    n, _k = o.shape
    perm, signs = basis(S, name)
    g = trellis_tiles_geometry(target_fmt, o.shape)
    plane = bytearray()
    errs = []
    for first in range(0, n, 4096):
        end = min(first + 4096, n)
        rows = unbound_rows(U, name, first, end)
        tiles, norms, rel_err = encode_absmax(rows, perm, signs, bits)
        errs.append(rel_err)
        yield tiles.cpu().numpy().tobytes()
        plane.extend(norms.cpu().view(torch.int16).numpy().astype("<i2").tobytes())
        del rows, tiles, norms
    yield bytes(g.scale_plane_offset - g.code_plane_bytes)
    yield bytes(plane)
    del perm, signs
    print(f"  [STQ{bits}] {name:56s} shape={tuple(o.shape)} mean_rel_err={sum(errs)/len(errs):.6f}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Build NemoChonk Nano 95B-A7B Unbound dense6.ninfer in a single pass.")
    ap.add_argument("--stq", type=Path, required=True, help="Preview STQ-3bit v4 .ninfer path")
    ap.add_argument("--unbound", type=Path, required=True, help="Unbound MXFP4 v4 .ninfer path")
    ap.add_argument(
        "--changes",
        type=Path,
        default=REPO_ROOT / "scripts/aw2-nemochonk/ninfer-lab/models/stq/unbound_changes.json",
        help="Path to unbound_changes.json",
    )
    ap.add_argument("--out", type=Path, required=True, help="Output dense6 .ninfer path")
    ap.add_argument("--dry-run", action="store_true", help="Print plan without writing")
    args = ap.parse_args()

    t0 = time.monotonic()
    S = Art(args.stq)
    U = Art(args.unbound)
    ch = json.loads(args.changes.read_text())

    layers = sorted(int(n.split("/")[2]) for n in S.b if n.startswith("text/") and n.endswith("/experts/w1"))
    assert len(layers) == 28, f"Expected 28 MoE layers, found {len(layers)}"

    replace = {"text/tok_embeddings/weight"}
    for l in layers:
        replace.update((f"text/layers/{l}/experts/w1", f"text/layers/{l}/experts/w2"))

    missing_exp = [n for n in ch["experts"] if n not in replace]
    assert not missing_exp, f"Edited experts not covered by replace: {missing_exp}"

    a = S.a
    d = a.directory
    bindings = dict(d.bindings)
    uses = {u["parameter"]: u for u in d.uses}

    skip: set[int] = set()
    insert: dict[int, int] = {}
    for name in sorted(replace):
        b = S.b[name]
        ids = {p["object"] for p in b.get("parts", [b])}
        assert not ids.intersection(skip)
        skip.update(ids)
        oid = min(ids)
        insert[oid] = U.b[name]["object"]
        bindings[name] = {"object": oid}
        uses.pop(name, None)
        if name in U.uses:
            uses[name] = U.uses[name]

    widen: dict[int, str] = {
        b["object"]: n
        for n, b in S.b.items()
        if n.startswith("text/")
        and n not in replace
        and "object" in b
        and S.obj[b["object"]].format == "stq5_row_bf16"
    }

    copy_from_u: dict[int, str] = {}
    reencode_same_from_u: dict[int, str] = {}
    for name in ch["matrices"]:
        if name in replace:
            continue
        oid = S.b[name]["object"]
        if oid in widen:
            continue
        so = S.obj[oid]
        uo = U.obj[U.b[name]["object"]]
        if so.format == "fp32":
            assert uo.format == "fp32" and uo.bytes == so.bytes, f"Mismatch for fp32 {name}: {so} vs {uo}"
            copy_from_u[oid] = name
        else:
            reencode_same_from_u[oid] = name

    print("=== Conversion Plan ===", flush=True)
    print(f"  STQ source      : {args.stq}", flush=True)
    print(f"  Unbound source  : {args.unbound}", flush=True)
    print(f"  Output          : {args.out}", flush=True)
    print(f"  MoE layers      : {len(layers)} (all 28 replaced with Unbound MXFP4 + BF16 tok_embeddings)", flush=True)
    print(f"  Widen STQ5->STQ6: {len(widen)} text matrices (re-encoded from Unbound)", flush=True)
    print(f"  FP32 from U     : {len(copy_from_u)} matrices (unbound_changes non-STQ5 fp32, e.g. router_biases)", flush=True)
    print(f"  Other U reencode: {len(reencode_same_from_u)} matrices", flush=True)

    specs = []
    sources = []
    for o in a.objects:
        if o.id in insert:
            src = U.a
            donor = U.obj[insert[o.id]]
            specs.append(dataclasses.replace(_spec(donor), id=o.id))
        elif o.id in widen:
            src = a
            donor = o
            specs.append(dataclasses.replace(_spec(o), format="stq6_row_bf16"))
        elif o.id in copy_from_u:
            src = U.a
            donor = U.obj[U.b[copy_from_u[o.id]]["object"]]
            specs.append(dataclasses.replace(_spec(donor), id=o.id))
        elif o.id in reencode_same_from_u:
            src = a
            donor = o
            specs.append(_spec(o))
        elif o.id in skip:
            continue
        else:
            src = a
            donor = o
            specs.append(_spec(o))
        sources.append((src, donor))

    print(f"  Total output objects: {len(specs)}", flush=True)
    if args.dry_run:
        S.close()
        U.close()
        return

    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp_out = args.out.with_suffix(".ninfer.partial")
    if tmp_out.exists():
        tmp_out.unlink()

    metadata = dict(d.metadata, name="Mistral-5-Nano-95B-A7B-Unbound-dense6")
    provenance = dict(
        d.provenance,
        sources={
            "stq": {"path": str(args.stq)},
            "unbound": {"path": str(args.unbound)},
            "changes": {"path": str(args.changes)},
        },
    )
    index = {src: {obj.id: i for i, obj in enumerate(src.objects)} for src in (a, U.a)}

    with ArtifactWriter(
        tmp_out,
        specs,
        components=d.components,
        bindings=bindings,
        uses=list(uses.values()),
        metadata=metadata,
        provenance=provenance,
        version=4,
    ) as writer:
        for spec, (src, o) in zip(specs, sources, strict=True):
            if spec.id in widen:
                writer.write_object(spec.id, stream_stq_rows(S, U, widen[spec.id], "stq6_row_bf16", 6))
                continue
            if spec.id in reencode_same_from_u:
                name = reencode_same_from_u[spec.id]
                writer.write_object(spec.id, stream_stq_rows(S, U, name, spec.format, bits_of(spec.format)))
                continue
            chunks = src.iter_object(o.id)
            writer.write_object(spec.id, _digest(src, index[src][o.id], chunks))

    S.close()
    U.close()

    checked = Artifact.open(str(tmp_out))
    n_objs = len(checked.objects)
    sz = tmp_out.stat().st_size
    tmp_out.rename(args.out)
    dt = time.monotonic() - t0
    print(f"DONE: {args.out} ({sz:,} bytes / {sz / (1 << 30):.2f} GiB, {n_objs} objects) in {dt:.1f}s", flush=True)


if __name__ == "__main__":
    main()
