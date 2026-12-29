# Unbound STQ: re-encode Unbound's edited tensors into the upstream Preview STQ artifact's widths and bases,
# with upstream's stq_absmax method (tools/convert/orbitquant.py).
import os, json, sys
import numpy as np, torch
sys.path.insert(0, os.path.expanduser("~/ninfer-lab/src/ninfer-stq-graft"))
from tools.artifact.reader import Artifact
from tools.artifact.formats import TRELLIS_FORMATS
from tools.artifact.layouts import trellis_tiles_geometry
from tools.convert.gguf_blocks import dequantize_mxfp4
from tools.convert import coded_bf16
from tools.artifact.formats import get_format
from tools.convert.orbitquant import _rotated
from orbitquant.trellis import encode_stq
from orbitquant.codebooks.stq import decode_stq

DEV = torch.device("cuda")
STQ = os.path.expanduser("~/ninfer-lab/models/stq/NemoChonk-Nano-95B-A7B-OrbitQuant-STQ-2.5bit-ninferall-v4.ninfer")
UNB = os.path.expanduser("~/ninfer-lab/models/Mistral-5-Nano-95B-A7B-Unbound-MXFP4-ninferall-v4.ninfer")

class Art:
    def __init__(self, path):
        self.a = Artifact.open(path); self.fd = os.open(path, os.O_RDONLY)
        self.obj = {o.id: o for o in self.a.directory.objects}
        self.b = self.a.directory.bindings
        self.uses = {u["parameter"]: u for u in self.a.directory.uses}
    def raw(self, oid, off, n):
        o = self.obj[oid]; return os.pread(self.fd, n, self.a.payload_offset + o.offset + off)

def unbound_rows(U, name, r0, r1):
    """FP32 rows [r0, r1) of Unbound's matrix `name`."""
    o = U.obj[U.b[name]["object"]]; n, k = o.shape
    if o.format == "gguf_mxfp4":
        rb = k // 32 * 17
        blk = np.frombuffer(U.raw(o.id, r0 * rb, (r1 - r0) * rb), np.uint8).reshape(r1 - r0, rb)
        return torch.from_numpy(dequantize_mxfp4(blk).astype(np.float32))
    if o.format == "bf16":
        w = np.frombuffer(U.raw(o.id, r0 * k * 2, (r1 - r0) * k * 2), "<u2").reshape(r1 - r0, k)
    elif o.format.startswith("bf16_c"):
        spec = get_format(o.format); per_row = o.bytes // n
        enc = np.frombuffer(U.raw(o.id, r0 * per_row, (r1 - r0) * per_row), np.uint8).reshape(r1 - r0, per_row)
        w = coded_bf16.decode(enc, spec)
    else:
        raise ValueError(o.format)
    return torch.from_numpy((w.astype(np.uint32) << 16).view(np.float32).copy())

def basis(S, name):
    aux = S.uses[name]["auxiliaries"]
    out = []
    for role, dt in (("rpbh_permutation", "<i4"), ("rpbh_signs", "i1")):
        o = S.obj[aux[role]["object"]]
        out.append(torch.from_numpy(np.frombuffer(S.raw(o.id, 0, o.bytes), dt).reshape(o.shape).copy()).to(DEV))
    return out[0].long(), out[1]

def stq_pieces(S, name, k):
    """(object, first row in object, logical first row, rows) of the STQ binding."""
    b = S.b[name]
    parts = [b] if "object" in b else b["parts"]
    out, logical = [], 0
    for p in parts:
        o = S.obj[p["object"]]
        lo, hi = p.get("range", [0, o.shape[0] * o.shape[1]])
        assert lo % k == 0 and hi % k == 0
        out.append((o, lo // k, logical, (hi - lo) // k)); logical += (hi - lo) // k
    return out

def piece_for(pieces, r0, r1):
    for o, orow, lrow, n in pieces:
        if lrow <= r0 and r1 <= lrow + n:
            return o, orow + (r0 - lrow)
    raise ValueError("rows span pieces")

def bits_of(fmt):
    b = TRELLIS_FORMATS[fmt].rate / 16
    return int(b) if b == int(b) else b

def encode_absmax(rows, perm, signs, bits):
    """stq_absmax of tools/convert/orbitquant.py on FP32 rows."""
    k = rows.shape[1]
    rows = _rotated(rows.to(DEV, torch.float32), perm, signs)
    scale = rows.norm(dim=1).clamp_min(1e-10) * k ** -0.5
    tiles = encode_stq(rows / scale[:, None], bits=bits)
    codes = decode_stq(tiles, bits=bits, out_features=rows.shape[0], in_features=k).to(torch.float32)
    energy = (codes * codes).sum(1)
    fit = (codes * rows).sum(1) / energy.clamp_min(1e-10)
    norms = (torch.where(fit > 0, fit, scale) * k ** 0.5).to(torch.bfloat16)
    return tiles, norms, rows, codes

def stq_decode_rows(S, o, orow, n, k):
    fmt = TRELLIS_FORMATS[o.format]; rb = fmt.row_bytes(k); g = trellis_tiles_geometry(o.format, o.shape)
    tiles = torch.from_numpy(np.frombuffer(S.raw(o.id, orow * rb, n * rb), np.uint8).copy()).to(DEV)
    norms = torch.from_numpy(np.frombuffer(S.raw(o.id, g.scale_plane_offset + orow * 2, n * 2), "<u2").astype(np.uint32) << 16).view(torch.float32).to(DEV)
    codes = decode_stq(tiles, bits=bits_of(o.format), out_features=n, in_features=k).to(torch.float32)
    return codes * norms[:, None] * k ** -0.5
