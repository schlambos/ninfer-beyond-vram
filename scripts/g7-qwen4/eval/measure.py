"""Use G7's Qwen4 launch settings and fixed requests."""
import json, os, shlex, subprocess as sp, sys, urllib.request
from pathlib import Path
lab = Path.home() / "ninfer-lab"
bin_dir = lab / "build/qwen4-g7-opt-sm75/apps"
models = lab / "models"
incumbent = models / "qwen4"
ud = models / "qwen4-ud35"
table = incumbent / "Qwen4-35B-A3B-ngram-table-BF16-ninfer-v3.ninfer"
name, mode = sys.argv[1:3]
out = Path(name)
out.mkdir(exist_ok=True)
old = name == "GSQ"
model = (incumbent / "Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-Uncensored-ninfer-v3.ninfer" if old
         else ud / f"Qwen4-35B-A3B-UD3.5-{name}-ninfer-v4.ninfer")
assert model.is_file()
profile = lab / "config/qwen4/device-profiles.json"
if mode == "ppl":
    corpus = lab/"evidence/g7-qwen4-rect-20261228/ppl/wikitext-40960.txt"
    with (out/"ppl.log").open("w") as log:
        sp.run([bin_dir/"ninfer-perplexity",model,"--text",corpus,"--context","4096","--stride","2048",
                "--kv-dtype","int8","--expert-residency","host","--embedding-residency","host",
                "--expert-cache-mib","auto","--ngram-table",table,"--ngram-residency","disk",
                "--output",out/"ppl"],stdout=log,stderr=sp.STDOUT,check=True,
               env=dict(os.environ,NINFER_DEVICE_PROFILES=str(profile)))
    print(name,json.loads((out/"ppl/report.json").read_text())["overall"])
    sys.exit()
def run(*cmd):
    sp.run(["python3",*cmd],check=True)
def measure():
    info=json.load(urllib.request.urlopen("http://127.0.0.1:8080/v1/models"))
    assert info["data"][0]["id"]=="Qwen4-35B-A3B",info
    if mode != "long":
        run("behaviour.py",out/"behaviour.json")
        if mode == "history": return
        run("quality.py","http://127.0.0.1:8080",out/"quality.json")
    short = "short_prose_1024,short_code_384,med_2k_384"
    long = "med_9k_384,arch_32k_512,arch_65k_512,arch_131k_1024"
    plan = {"short":short, "long":long, "full":short+","+long}[mode]
    run("tools/bench.py","--unit","ninfer-qwen4.service","--reqdir","requests","--outdir",out,
        "--plan",plan,"--idle-before","0","--idle-after","0","--gap","0")
    for line in (out/"results.jsonl").read_text().splitlines():
        r=json.loads(line)
        print(name,r["name"],r["status"],r["decode_tok_s"],r["reasoning_tokens"],r["finish_reason"])
if mode == "long":
    measure()
    sys.exit()
if sp.run(["pgrep","-x","ninfer-serve"]).returncode == 0:
    raise RuntimeError("another server is running")
text = (lab/"config/qwen4/run-qwen4.sh").read_text().split("exec ",1)[1].replace("\\\n"," ")
flags = shlex.split(text.replace("$M/",str(incumbent)+"/"))[2:-1]
with (out/"server.log").open("w") as log:
    with sp.Popen([bin_dir/"ninfer-serve",model,*flags],stdout=sp.PIPE,stderr=sp.STDOUT,text=True) as server:
        try:
            import threading
            def copy():
                for line in server.stdout:
                    log.write(line)
                    log.flush()
            for line in server.stdout:
                log.write(line)
                log.flush()
                if "expert cache " in line or "engine ready" in line: print(line.strip())
                if "listening on http" in line: break
            else:
                raise RuntimeError((out/"server.log").read_text()[-1400:])
            reader=threading.Thread(target=copy)
            reader.start()
            measure()
        finally:
            server.terminate()
            server.wait()
            if "reader" in globals(): reader.join()
