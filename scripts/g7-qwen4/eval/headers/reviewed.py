"""Run the AW2 median checks on the answers already reviewed."""
from pathlib import Path
import json,re,sys
for q in sys.argv[1:]:
    p=Path(q)/"quality.json"
    d=json.loads(p.read_text())
    r=d["results"][0]
    ns={"__builtins__":{"len":len,"ValueError":ValueError,"float":float,"int":int,"list":list}}
    exec(re.search(r"```(?:python)?\n(.*?)```",r["content"],re.S)[1],ns)
    f=ns["median_sorted"]
    ok=f([1,2,3])==2 and f([1,2,3,4])==2.5 and f([5])==5 and f([-3,-1])==-2
    r.update(ok=ok,detail="reviewed and executed, 4 asserts: "+str(ok))
    d["passed"]=sum(x["ok"] for x in d["results"])
    p.with_name("graded.json").write_text(json.dumps(d,indent=1))
    print(q,d["passed"],[(v["name"],(v["usage"] or {}).get("completion_tokens_details",{}).get("reasoning_tokens")) for v in d["results"]])
