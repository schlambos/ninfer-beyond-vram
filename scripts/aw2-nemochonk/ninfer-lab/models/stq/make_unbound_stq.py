# Builds the Unbound STQ artifact: upstream's Preview STQ 2.5-bit file with every tensor that Unbound
# edited (relative to Preview) replaced. Edited routed experts and matrices are re-encoded from
# Unbound's own values with upstream's stq_absmax method (tools/convert/orbitquant.py), at the width
# and in the RPBH basis that upstream's file gives them; FP32 tensors are copied. Everything else stays
# bit for bit. The v4 digest table is recomputed for the objects that changed.
import hashlib, shutil, sys
from patchlib import *
from tools.artifact import v4
from tools.artifact.framing import HEADER

OUT = os.path.expanduser("~/ninfer-lab/models/stq/Mistral-5-Nano-95B-A7B-Unbound-OrbitQuant-STQ-2.5bit-ninferall-v4.ninfer")
if not os.path.exists(OUT + ".partial"):
    print("copying", flush=True); shutil.copyfile(STQ, OUT + ".partial")
S = Art(STQ); U = Art(UNB)
ch = json.load(open("unbound_changes.json"))
wfd = os.open(OUT + ".partial", os.O_RDWR)
touched = set()

def write(o, off, data):
    os.pwrite(wfd, data, S.a.payload_offset + o.offset + off); touched.add(o.id)

def put_rows(o, orow, tiles, norms, k):
    rb = TRELLIS_FORMATS[o.format].row_bytes(k); g = trellis_tiles_geometry(o.format, o.shape)
    n = norms.shape[0]
    write(o, orow * rb, tiles.reshape(n, rb).cpu().numpy().tobytes())
    write(o, g.scale_plane_offset + orow * 2, norms.cpu().view(torch.int16).numpy().astype("<i2").tobytes())

err = []
for name, experts in ch["experts"].items():
    k = S.obj[stq_pieces(S, name, 0 or U.obj[U.b[name]["object"]].shape[1])[0][0].id].shape[1]
    pieces = stq_pieces(S, name, k); perm, signs = basis(S, name)
    rows_per = U.obj[U.b[name]["object"]].shape[0] // 512
    groups = {}
    for e in experts:
        o, orow = piece_for(pieces, e * rows_per, (e + 1) * rows_per)
        groups.setdefault(o.id, []).append((e, orow))
    for oid, items in groups.items():
        o = S.obj[oid]
        for i in range(0, len(items), 8):
            batch = items[i:i + 8]
            w = torch.cat([unbound_rows(U, name, e * rows_per, (e + 1) * rows_per) for e, _ in batch])
            tiles, norms, rot, codes = encode_absmax(w, perm, signs, bits_of(o.format))
            rb = TRELLIS_FORMATS[o.format].row_bytes(k)
            tiles = tiles.reshape(len(batch) * rows_per, rb)
            for j, (e, orow) in enumerate(batch):
                sl = slice(j * rows_per, (j + 1) * rows_per)
                put_rows(o, orow, tiles[sl], norms[sl], k)
            d = codes * norms.float()[:, None] * k ** -0.5
            err.append(((d - rot) ** 2).sum().item() / (rot ** 2).sum().item())
    print(name, len(experts), "experts, mean rel err %.4f" % (sum(err[-len(groups):]) / len(groups)), flush=True)

for name in ch["matrices"]:
    o = S.obj[S.b[name]["object"]]; uo = U.obj[U.b[name]["object"]]
    if o.format == "fp32":
        assert uo.format == "fp32" and uo.bytes == o.bytes
        write(o, 0, U.raw(uo.id, 0, uo.bytes)); continue
    n, k = o.shape; perm, signs = basis(S, name)
    tiles, norms, rot, codes = encode_absmax(unbound_rows(U, name, 0, n), perm, signs, bits_of(o.format))
    put_rows(o, 0, tiles, norms, k)
    d = codes * norms.float()[:, None] * k ** -0.5
    print(name, o.format, "rel err %.5f" % (((d - rot) ** 2).sum().item() / (rot ** 2).sum().item()), flush=True)

os.fsync(wfd)
# Recompute the digests of touched objects, then the directory (same length).
objs = list(S.a.directory.objects); hashes = bytearray(S.a.hashes[64:])
for i, o in enumerate(objs):
    if o.id not in touched: continue
    h = hashlib.sha256(); left = o.bytes; off = S.a.payload_offset + o.offset
    while left:
        b = os.pread(wfd, min(left, 64 << 20), off); h.update(b); off += len(b); left -= len(b)
    hashes[32 * i:32 * i + 32] = h.digest()
encoded = v4.encode(S.a.directory.to_json(), S.a.storage, S.a.profile, bytes(hashes))
old = os.pread(S.fd, len(encoded), HEADER.size)
assert len(encoded) == len(old)
os.pwrite(wfd, encoded, HEADER.size); os.fsync(wfd); os.close(wfd)
os.rename(OUT + ".partial", OUT)
Artifact.open(OUT)  # validates header, directory and digest table shape
print("touched objects", len(touched), "->", OUT)
