"""AW2 Unbound bank mixtures. Adapted from tools/artifact/pack.py:repack and
models/stq/make_unbound_stq3.py. Use the original artifact writer and encoded bytes."""
from pathlib import Path
import json, sys
lab=Path.home()/"ninfer-lab"
sys.path.insert(0,str(lab/"models/stq"))
from patchlib3 import Art,UNB,stq_pieces,piece_for,bits_of
from tools.artifact.pack import _spec, _digest, ArtifactWriter
from orbitquant.calibration.bits import expected_error

S=Art(next((lab/"models/stq3").glob("Mistral*.ninfer")))
U=Art(UNB)
def rank():
    profile=json.load(open("dev-counts.json"))
    assert profile["artifact_id"]==S.a.artifact_id.hex()
    layers=sorted(int(n.split("/")[2]) for n in S.b if n.startswith("text/") and n.endswith("/experts/w1"))
    order=[]
    for layer,counts in zip(layers,profile["counts"],strict=True):
        # Counted routes differ by bank: bulk full-layer transfers bypass the counters.
        freq={e:c/sum(counts) for e,c in enumerate(counts)}
        err=0
        added=0
        for proj in ("w1","w2"):
            name=f"text/layers/{layer}/experts/{proj}"
            obj=U.obj[U.b[name]["object"]]
            n,k=obj.shape
            pieces=stq_pieces(S,name,k)
            step=n//len(counts)
            bits={e:bits_of(piece_for(pieces,e*step,(e+1)*step)[0].format) for e in freq}
            err+=expected_error(freq,bits)
            added+=sum(freq[e]*(obj.bytes/len(counts)-step*(k*b/8+2)) for e,b in bits.items())
        order.append(dict(layer=layer,routes=sum(counts),error=err,extra_bytes=added,score=err/added))
    order.sort(key=lambda item:-item["score"])
    Path("ranking.json").write_text(json.dumps(order,indent=2))
    return [r["layer"] for r in order]

def six_rows(name):
    # Reuse make_unbound_stq3.py's encode_absmax and codes/norm planes.
    from patchlib3 import basis,unbound_rows,encode_absmax,torch,trellis_tiles_geometry
    o=U.obj[U.b[name]["object"]]
    n,k=o.shape
    perm,signs=basis(S,name)
    g=trellis_tiles_geometry("stq6_row_bf16",o.shape)
    plane=bytearray()
    for first in range(0,n,4096):
        rows=unbound_rows(U,name,first,min(first+4096,n))
        tiles,norms,_,_=encode_absmax(rows,perm,signs,6)
        yield tiles.cpu().numpy().tobytes()
        plane.extend(norms.cpu().view(torch.int16).numpy().astype("<i2").tobytes())
    yield bytes(g.scale_plane_offset-g.code_plane_bytes)
    yield bytes(plane)

def make(tag,layers,extra,six=False):
    output=Path(tag+".ninfer")
    if output.exists(): raise FileExistsError(output)
    replace={"text/tok_embeddings/weight",*extra}
    for l in layers:
        replace.update(f"text/layers/{l}/experts/{w}" for w in ("w1","w2"))
    a=S.a
    d=a.directory
    bindings=dict(d.bindings)
    uses={u["parameter"]:u for u in d.uses}
    skip=set()
    insert={}
    widen={b["object"]:n for n,b in S.b.items() if six and n.startswith("text/")
           and n not in replace and "object" in b and S.obj[b["object"]].format=="stq5_row_bf16"}
    for name in sorted(replace):
        b=S.b[name]
        ids={p["object"] for p in b.get("parts",[b])}
        assert not ids.intersection(skip)
        skip.update(ids)
        oid=min(ids)
        insert[oid]=U.b[name]["object"]
        bindings[name]={"object":oid}
        uses.pop(name,None)
        if name in U.uses: uses[name]=U.uses[name]
    import dataclasses
    specs=[]
    sources=[]
    for o in a.objects:
        if o.id in insert:
            src=U.a
            donor=U.obj[insert[o.id]]
            specs.append(dataclasses.replace(_spec(donor),id=o.id))
        elif o.id in widen:
            src=a
            donor=o
            specs.append(dataclasses.replace(_spec(o),format="stq6_row_bf16"))
        elif o.id in skip:
            continue
        else:
            src=a
            donor=o
            specs.append(_spec(o))
        sources.append((src,donor))
    print(tag,"MXFP4 layers",layers,"exact dense",len(extra)+1,flush=True)
    metadata=dict(d.metadata,name="Mistral-5-Nano-95B-A7B-Unbound-"+tag)
    provenance=dict(d.provenance,sources={"stq":{"path":str(S.a.path)},"unbound":{"path":UNB}})
    index={src:{obj.id:i for i,obj in enumerate(src.objects)} for src in (a,U.a)}
    with ArtifactWriter(output,specs,components=d.components,bindings=bindings,
                        uses=list(uses.values()),metadata=metadata,provenance=provenance,
                        version=4) as writer:
        for spec,(src,o) in zip(specs,sources,strict=True):
            if spec.id in widen:
                name=widen[spec.id]
                print("STQ6",name,flush=True)
                writer.write_object(spec.id,six_rows(name))
                continue
            chunks=src.iter_object(o.id)
            writer.write_object(spec.id,_digest(src,index[src][o.id],chunks))
    print(output,output.stat().st_size,flush=True)

if __name__=="__main__":
    order=rank()
    print("rank",order)
    for arg in sys.argv[1:]:
        tag,count=arg.split(":")
        make(tag,order[:int(count)],[],six=tag=="dense6")
