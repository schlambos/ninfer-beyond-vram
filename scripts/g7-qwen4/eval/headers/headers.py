"""Apply NInfer's text/MTP shape and type checks to directory data only."""
from pathlib import Path
from types import SimpleNamespace
import json
from tools.convert.qwen4_exp import text_config
from tools.convert.qwen4_exp_gguf import validate,validate_mtp
from tools.convert.sources.gguf import TYPE_IDS,BLOCK_GEOMETRY
root=Path.home()/"ninfer-lab/models/qwen4-ud35"
config=text_config(json.loads((root/"qwen4-release/config.json").read_text()))
for f in sorted(Path(__file__).parent.glob("hdr-UD-*.json")):
    if f.name.endswith("-2.json"):continue
    h=json.loads(f.read_text())
    ts={}
    for n,shape,t in h["tensors"]:
        typ=TYPE_IDS[t]
        assert shape[0]%BLOCK_GEOMETRY[typ][0]==0,(n,shape,t)
        ts[n]=SimpleNamespace(shape=tuple(reversed(shape)),type_id=typ,type_name=t)
    # Only names, shapes, types and metadata were collected. No payload length check.
    d=SimpleNamespace(tensors=ts,kv=h["kv"],path=f,truncated=lambda:False)
    validate(d,config)
    validate_mtp(d,config["num_experts"],config)
    print(f.stem,len(ts))
