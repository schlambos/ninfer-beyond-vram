"""Continue AW2's existing STQ calibration and run its original measurements."""
from pathlib import Path
from subprocess import run, Popen, STDOUT
import json, os, sys, time, urllib.request

root = Path.home() / "nemochonk-opt"
work = root / "stq-graft"
os.chdir(work)
donor = Path.home() / "engram-donor"
url = "http://127.0.0.1:8080"
model = "Mistral-5-Nano-95B-A7B-Unbound"
sim = root / "stq-sim"
def read(path):
    return json.loads(Path(path).read_text())
def save(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2) + "\n")
def score(name, corpus="dev"):
    return read(f"runs/{corpus}_{name}/report.json")["overall"]["mean_nll"]
def measure(name, corpus):
    run(["bash","ppl.sh",name,corpus,name],check=True)
    return score(name,corpus)
def choose():
    # Sweep strengths were computed from the STQ gate margins. Use only dev to fit.
    plan = read("wave1_plan.json")
    values = {p["tag"]:score(p["tag"]) for p in plan}
    values["unbound_cal"] = score("unbound")
    base = score("base")
    best = min(values, key=values.get)
    def manifest(tag):
        return read(f"manifests/{tag}.json")
    cfg = manifest(best)
    tau = cfg["tau"][0]
    points = [(0.,base)] + sorted((manifest(tag)["alpha"][0],v) for tag,v in values.items()
                                  if manifest(tag)["tau"][0] == tau)
    i = points.index((cfg["alpha"][0],values[best]))
    print("Dev:", values, "base", base, "best graft", best)
    if i+1 < len(points) and values[best] < base:
        # Interpolate only at a bracketed minimum; measure the vertex on dev too.
        (a,x),(b,y),(c,z) = points[i-1:i+2]
        left, right = (y-x)/(b-a), (z-y)/(c-b)
        if right > left:
            vertex = round((a+b-left*(c-a)/(right-left))/2,6)
            if a < vertex < c and vertex != b:
                cfg["alpha"][0] = vertex
                save("manifests/stq_vertex.json",cfg)
                values["stq_vertex"] = measure("stq_vertex","dev")
                best = min(values,key=values.get)
    cfg = manifest(best)
    save("selection.json",dict(tag=best,dev=values[best],base=base,manifest=cfg))
    print("Selected",best,cfg["tau"],cfg["alpha"])
    if best != "unbound_cal":
        save("manifests/stq_shuf.json",dict(cfg,mode="shuffled"))
        measure("stq_shuf","dev")
        measure(best,"ho")
        measure("stq_shuf","ho")
    return best

def python(script,*args,log=None):
    cmd = ["python3",str(script),*map(str,args)]
    if log:
        with open(log,"w") as out:
            run(cmd,stdout=out,stderr=STDOUT,check=True)
        print(Path(log).read_text()[-850:])
    else:
        run(cmd,check=True)

def ready(proc):
    while proc.poll() is None:
        try:
            with urllib.request.urlopen(url+"/health",timeout=3) as response:
                if response.status == 200:
                    return
        except OSError:
            time.sleep(1)
    raise RuntimeError(f"Server exited {proc.returncode}")

def compare(tag,label,scoring=False):
    # Adapt the existing loopback launcher to retain ownership of just this child.
    text = Path("serve-graft-test.sh").read_text().split("\nfor i in ")[0]
    text = text.replace("nohup $B ", "exec $B ").rstrip().removesuffix("&")
    log = work/f"{label}.log"
    proc = Popen(["bash","-c",text,"serve-graft-test.sh",tag,str(log),
                  *(["--prompt-logprobs"] if scoring else [])])
    try:
        ready(proc)
        if scoring:
            for suffix in ("","_own"):
                out = work/f"grafted{suffix}.json"
                python(root/"simdump.py",out,url+"/v1",model,*(["own"] if suffix else []))
                for reference in ("ref_exact","test_stq3u"):
                    print("Agreement with",reference,suffix)
                    python(root/"simcmp.py",sim/f"{reference}{suffix}.json",out)
        else:
            python(root/"bench_quick.py",log,2,400,url+"/v1/chat/completions",model,
                   log=f"{label}_bench.txt")
            ev = work/f"{label}_eval65.json"
            python(donor/"eval_run.py",url,donor/"eval_set.jsonl",ev)
    finally:
        if proc.poll() is None:
            proc.terminate()
        proc.wait()

if __name__ == "__main__":
    choose()
