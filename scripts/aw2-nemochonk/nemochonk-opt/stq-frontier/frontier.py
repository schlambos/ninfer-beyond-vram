"""AW2 Nano. Use the original STQ graft comparison and similarity tools."""
from pathlib import Path
from contextlib import contextmanager
import json, os, runpy, sys, urllib.request
from subprocess import Popen, run

root = Path.home()/"nemochonk-opt"
work = root/"stq-frontier"
graft = root/"stq-graft"
tools = runpy.run_path(str(graft/"finish-graft.py"))
os.chdir(work)
url,model,python,sim,donor = (tools[k] for k in ("url","model","python","sim","donor"))
base = next((Path.home()/"ninfer-lab/models/stq3").glob("Mistral*.ninfer"))
manifest = graft/"manifests/t650_cf010.json"

@contextmanager
def serve(tag, artifact, cfg, *flags):
    text = (graft/"serve-graft-test.sh").read_text().split("\nfor i in ")[0]
    text = text.replace("nohup $B ", "exec $B ").rstrip().removesuffix("&")
    if artifact.stem=="dense6":
        text=text.replace("--prefill-chunk 256","--prefill-chunk 128")
    log = work/f"{tag}.log"
    proc = Popen(["bash","-c",text,"serve-graft-test.sh","none",str(log),
                  *(["--engram-graft",str(cfg)] if cfg else []),*flags],
                 env=dict(os.environ,STQ_MODEL=str(artifact)))
    try:
        tools["ready"](proc)
        yield log
    except Exception:
        print(log.read_text()[-1500:])
        raise
    finally:
        if proc.poll() is None:
            proc.terminate()
        proc.wait()

def profile():
    dev=root/"unbound-calib-20261228/corpus_dev"
    with serve("routing",base,manifest,"--expert-profile-out",str(work/"dev-counts.json")):
        for item in json.loads((dev/"manifest.json").read_text())["streams"]:
            body=json.dumps(dict(model=model,prompt=(dev/item["path"]).read_text(),
                                 max_tokens=1,temperature=0)).encode()
            req=urllib.request.Request(url+"/v1/completions",body,{"Content-Type":"application/json"})
            print(item["id"],json.load(urllib.request.urlopen(req,timeout=3600))["usage"]["prompt_tokens"])
    print("Dev routing recorded", (work/"dev-counts.json").stat().st_size)

def measure(tag, artifact, cfg, *steps):
    if "eval" in steps:
        with serve(tag,artifact,cfg) as log:
            python(root/"bench_quick.py",log,2,400,url+"/v1/chat/completions",model,
                   log=str(work/f"{tag}_bench.txt"))
            python(donor/"eval_run.py",url,donor/"eval_set.jsonl",work/f"{tag}_eval65.json")
    if "sim" in steps:
        with serve(tag+"_score",artifact,cfg,"--prompt-logprobs"):
            for suffix in ("","_own"):
                out = work/f"{tag}{suffix}.json"
                python(root/"simdump.py",out,url+"/v1",model,*(["own"] if suffix else []))
                python(root/"simcmp.py",sim/f"ref_exact{suffix}.json",out)

if __name__ == "__main__":
    if sys.argv[1]=="profile":
        profile()
    else:
        tag,artifact,cfg,*steps=sys.argv[1:]
        measure(tag,base if artifact=="base" else work/(artifact+".ninfer"),
                manifest if cfg=="live" else None if cfg=="off" else work/(cfg+".json"),*steps)
