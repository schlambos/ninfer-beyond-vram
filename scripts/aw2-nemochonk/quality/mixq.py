"""mixq.py TAG:LAYERS[:RULE;RULE...] ...: AW2 Unbound mixtures with a per-tensor dense precision map.

Adapted from nemochonk-opt/stq-frontier/mix.py (itself adapted from tools/artifact/pack.py:repack and
models/stq/make_unbound_stq3.py). Same object writer, same digests, same expert ranking; the only
change is that each text dense tensor takes one of three forms:
  exact:<glob>  the Unbound source object (BF16 words or their 12-bit form)
  six:<glob>    the Unbound source rows re-encoded at six bits in the source's basis (mix.six_rows)
  keep          the STQ3 Unbound file's own object (five bits)
Later rules win. Rules are matched against the tensor names with fnmatch; `text/tok_embeddings/weight`
is always exact and the routed experts follow the ranked layer count."""
from pathlib import Path
import dataclasses, fnmatch, json, os, sys

lab = Path.home() / "ninfer-lab"
work = Path.home() / "nemochonk-opt/stq-frontier"
sys.path.insert(0, str(lab / "src/ninfer-stq-graft"))
sys.path.insert(0, str(lab / "models/stq"))
sys.path.insert(0, str(work))
os.chdir(work)
import mix
from mix import S, U, rank, six_rows, _spec, _digest, ArtifactWriter


def make(tag, layers, precision):
    output = Path(tag + ".ninfer")
    if output.exists():
        raise FileExistsError(output)
    replace = {"text/tok_embeddings/weight"} | {n for n, p in precision.items() if p == "exact"}
    widen = {n for n, p in precision.items() if p == "six"}
    for name in replace:
        assert name in S.b and name in U.b, name
    for name in widen:
        assert name in S.b and name in U.b, name
    for l in layers:
        replace.update(f"text/layers/{l}/experts/{w}" for w in ("w1", "w2"))
    a = S.a
    d = a.directory
    bindings = dict(d.bindings)
    uses = {u["parameter"]: u for u in d.uses}
    skip = set()
    insert = {}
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
    wide = {S.b[name]["object"]: name for name in widen if "object" in S.b[name]}
    specs = []
    sources = []
    for o in a.objects:
        if o.id in insert:
            src = U.a
            donor = U.obj[insert[o.id]]
            specs.append(dataclasses.replace(_spec(donor), id=o.id))
        elif o.id in wide:
            src = a
            donor = o
            specs.append(dataclasses.replace(_spec(o), format="stq6_row_bf16"))
        elif o.id in skip:
            continue
        else:
            src = a
            donor = o
            specs.append(_spec(o))
        sources.append((src, donor))
    print(tag, "MXFP4 layers", layers, "exact", len(replace) - 1 - 2 * len(layers),
          "six", len(widen), flush=True)
    metadata = dict(d.metadata, name="Mistral-5-Nano-95B-A7B-Unbound-" + tag)
    provenance = dict(d.provenance, sources={"stq": {"path": str(S.a.path)}, "unbound": {"path": mix.UNB}})
    index = {src: {obj.id: i for i, obj in enumerate(src.objects)} for src in (a, U.a)}
    with ArtifactWriter(output, specs, components=d.components, bindings=bindings,
                        uses=list(uses.values()), metadata=metadata, provenance=provenance,
                        version=4) as writer:
        for spec, (src, o) in zip(specs, sources, strict=True):
            if spec.id in wide:
                print("STQ6", wide[spec.id], flush=True)
                writer.write_object(spec.id, six_rows(wide[spec.id]))
                continue
            chunks = src.iter_object(o.id)
            writer.write_object(spec.id, _digest(src, index[src][o.id], chunks))
    print(output, output.stat().st_size, flush=True)


def precision(rules):
    names = [n for n in S.b if n.startswith("text/") and "/experts/" not in n]
    out = {}
    for rule in rules:
        form, pattern = rule.split(":", 1)
        assert form in ("exact", "six", "keep"), rule
        for name in names:
            if fnmatch.fnmatch(name, pattern):
                out[name] = form
    return {n: p for n, p in out.items() if p != "keep"}


if __name__ == "__main__":
    order = rank()
    print("rank", order)
    for arg in sys.argv[1:]:
        parts = arg.split(":")
        tag, count = parts[0], int(parts[1])
        rules = [r for r in ":".join(parts[2:]).split(";") if r]
        make(tag, order[:count], precision(rules))
