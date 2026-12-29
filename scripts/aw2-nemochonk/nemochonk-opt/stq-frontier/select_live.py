"""Run original disjoint NLL measurements or deploy a measured AW2 configuration."""
from frontier import *
import shutil

action,tag=sys.argv[1:]
name,mode=tag.rsplit("_",1)
artifact=work/f"{name}.ninfer"
cfg=manifest if mode=="g" else None
assert mode in ("plain","g")
one=name!="embed"
if one: os.environ["NINFER_NANO_ONE_BANK"]="1"
else: os.environ.pop("NINFER_NANO_ONE_BANK",None)
assert artifact.is_file()
if action in ("dev","ho"):
    # Keep the graft calibration's corpus selection, FP8 KV, profile, and 1024 context.
    text=(graft/"ppl.sh").read_text().replace("$D/runs/",str(work)+"/runs/")
    (work/"runs").mkdir(exist_ok=True)
    run(["bash","-c",text,"ppl.sh",tag,action,manifest.stem if cfg else ""],
        env=dict(os.environ,STQ_MODEL=str(artifact)),check=True)
    result=work/f"runs/{action}_{tag}/report.json"
    print(json.loads(result.read_text())["overall"])
elif action=="live":
    path=root/"serve-stq.sh"
    src=path.read_text()
    assert str(base) in src and str(manifest) in src
    backup=work/"serve-stq.before-frontier.sh"
    if not backup.exists(): shutil.copy2(path,backup)
    src=src.replace(str(base),str(artifact))
    if name=="dense6": src=src.replace("--prefill-chunk 256","--prefill-chunk 128")
    src="#!/bin/bash\n# Nano Unbound: "+tag+" (stq-frontier/mix.py)\n"+src[src.index("BIN="):]
    if not cfg:
        src=src.replace(f"  --engram-graft {manifest} \\\n","")
        assert "--engram-graft" not in src
    if one: src=src.replace("BIN=","export NINFER_NANO_ONE_BANK=1\nBIN=",1)
    tmp=work/"serve-stq.sh"
    tmp.write_text(src)
    tmp.chmod(path.stat().st_mode)
    run(["bash","-n",tmp],check=True)
    os.replace(tmp,path)
    run(["bash",path],check=True)
else: raise ValueError(action)
