#!/usr/bin/env python3
"""werr.py [SUBSTRING ...]: how much each STQ dense tensor of the STQ3 Unbound file differs from
the exact Unbound source, in the stored (rotated) basis. Prints the relative Frobenius error
||stored - source|| / ||source|| per tensor. CPU by default, --cuda for the GPU."""
import os, sys
import numpy as np, torch

sys.path.insert(0, os.path.expanduser("~/ninfer-lab/src/ninfer-stq-graft"))
from tools.artifact.reader import Artifact
from tools.artifact.formats import TRELLIS_FORMATS, get_format
from tools.artifact.layouts import trellis_tiles_geometry
from tools.convert import coded_bf16
from tools.convert.orbitquant import _rotated
from orbitquant.codebooks.stq import decode_stq

args = [a for a in sys.argv[1:] if not a.startswith("--")]
DEV = torch.device("cuda" if "--cuda" in sys.argv else "cpu")
H = os.path.expanduser("~")


class Art:
    def __init__(self, path):
        self.a = Artifact.open(path)
        self.fd = os.open(path, os.O_RDONLY)
        self.obj = {o.id: o for o in self.a.directory.objects}
        self.b = self.a.directory.bindings

    def raw(self, oid, off, n):
        o = self.obj[oid]
        return os.pread(self.fd, n, self.a.payload_offset + o.offset + off)


S = Art(H + "/ninfer-lab/models/stq3/Mistral-5-Nano-95B-A7B-Unbound-OrbitQuant-STQ-3bit-ninferall-v4.ninfer")
U = Art(H + "/ninfer-lab/models/Mistral-5-Nano-95B-A7B-Unbound-MXFP4-ninferall-v4.ninfer")
suses = {u["parameter"]: u for u in S.a.directory.uses}


def source_rows(name, r0, r1):
    o = U.obj[U.b[name]["object"]]
    n, k = o.shape
    if o.format == "bf16":
        w = np.frombuffer(U.raw(o.id, r0 * k * 2, (r1 - r0) * k * 2), "<u2").reshape(r1 - r0, k)
    else:
        spec = get_format(o.format)
        per_row = o.bytes // n
        enc = np.frombuffer(U.raw(o.id, r0 * per_row, (r1 - r0) * per_row), np.uint8).reshape(r1 - r0, per_row)
        w = coded_bf16.decode(enc, spec)
    return torch.from_numpy((w.astype(np.uint32) << 16).view(np.float32).copy())


def basis(name):
    aux = suses[name]["auxiliaries"]
    out = []
    for role, dt in (("rpbh_permutation", "<i4"), ("rpbh_signs", "<i1")):
        o = S.obj[aux[role]["object"]]
        out.append(torch.from_numpy(np.frombuffer(S.raw(o.id, 0, o.bytes), dt).reshape(o.shape).copy()).to(DEV))
    return out[0].long(), out[1]


def pieces(name, k):
    b = S.b[name]
    parts = [b] if "object" in b else b["parts"]
    out, logical = [], 0
    for p in parts:
        o = S.obj[p["object"]]
        lo, hi = p.get("range", [0, o.shape[0] * o.shape[1]])
        rows = (hi - lo) // k
        out.append((o, lo // k, logical, rows))
        logical += rows
    return out


def first_object(b):
    return S.obj[(b if "object" in b else b["parts"][0])["object"]]


names = [n for n, b in S.b.items()
         if n.startswith("text/") and "/experts/" not in n and ("object" in b or "parts" in b)
         and first_object(b).format.startswith("stq")]
if args:
    names = [n for n in names if any(a in n for a in args)]
print(len(names), "tensors", flush=True)
for name in sorted(names):
    perm, signs = basis(name)
    err = ref = 0.0
    fmt = None
    for o, orow, lrow, rows in pieces(name, S.obj[S.b[name]["object"]].shape[1]):
        fmt = o.format
        n, k = o.shape
        spec = TRELLIS_FORMATS[o.format]
        rb = spec.row_bytes(k)
        g = trellis_tiles_geometry(o.format, o.shape)
        bits = spec.rate / 16
        for r0 in range(0, rows, 2048):
            m = min(2048, rows - r0)
            tiles = torch.from_numpy(np.frombuffer(S.raw(o.id, (orow + r0) * rb, m * rb), np.uint8).copy()).to(DEV)
            norms = torch.from_numpy(np.frombuffer(S.raw(o.id, g.scale_plane_offset + (orow + r0) * 2, m * 2), "<u2").astype(np.uint32) << 16).view(torch.float32).to(DEV)
            codes = decode_stq(tiles, bits=bits, out_features=m, in_features=k).to(torch.float32)
            dec = codes * norms[:, None] * k ** -0.5
            src = _rotated(source_rows(name, lrow + r0, lrow + r0 + m).to(DEV), perm, signs)
            err += float(((dec - src) ** 2).sum())
            ref += float((src ** 2).sum())
    print(f"{(err / ref) ** 0.5:.5f}  {fmt:16s} {name}", flush=True)
