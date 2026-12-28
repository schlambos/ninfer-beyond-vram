import json
from pathlib import Path
prev=Path.home()/"ninfer-lab/evidence/g7-qwen4-rect-20261228"
for q in ("GSQ","IQ2_XS","IQ2_S","IQ2_M","Q2_K_XL","IQ3_XXS"):
    p=Path(q)
    if not p.exists():continue
    base=q=="GSQ" and not (p/"results.jsonl").exists()
    bench=(prev/"bench-port2" if base else p)/"results.jsonl"
    if not bench.exists():continue
    scores=[json.loads(line) for line in bench.read_text().splitlines()]
    print(q,[(round(r["decode_tok_s"] or 0,1),r["reasoning_tokens"],r["status"],r["finish_reason"]) for r in scores])
    quality=prev/"quality/port2.json" if base else p/"graded.json"
    if quality.exists():
        d=json.loads(quality.read_text())
        print("graded",d["passed"],"reasoning",[(x["usage"] or {}).get("completion_tokens_details",{}).get("reasoning_tokens",0) for x in d["results"]])
    for path in (p/"ppl/report.json",Path("ppl-"+q)/"report.json"):
        if path.exists():print("PPL",json.loads(path.read_text())["overall"]["perplexity"])
    b=json.loads((p/"behaviour.json").read_text())
    for k,r in b.items():
        u=r["usage"]
        print(k,u["prompt_tokens"],u.get("completion_tokens_details",{}).get("reasoning_tokens",0),r["choices"][0]["message"]["content"][:95])
