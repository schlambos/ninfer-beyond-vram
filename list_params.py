"""List the parameters the Agnes 3.1 Flash model builds, with shapes and projection flags."""
import sys

sys.path.insert(0, ".")
from tools.convert.qwen4_exp import build_model
from tools.convert.sources.hf_remote import RemoteSafetensorsSource

ROOT = "/home/matt/ninfer-lab/models/agnes31/src"
base = RemoteSafetensorsSource(
    "Agnes-AI/Agnes-3.1-Flash", "1dee682a8f3fd044fe6fc58c4306cb39124db1e5", ROOT,
    cache_bytes=1 << 30,
)
model = build_model(base, components=("text", "ngram", "mtp"))
config = model.components["text"]["config"]
print("layers", config["num_hidden_layers"], "ple", config["ple_layers"])
print("mtp config", model.components["mtp"]["config"])
names = list(model.parameters)
print("parameters", len(names))
seen = set()
for name in names:
    p = model.parameters[name]
    key = name
    for layer in range(48):
        key = key.replace(f"text/layers/{layer}/", "text/layers/N/")
    key = key.replace("mtp/layer/", "mtp/layers/0/")
    if key in seen:
        continue
    seen.add(key)
    print(f"{'P' if p.projection else '.'} {str(p.shape):24s} {p.direct_format or '-':12s} "
          f"{name}  <- {p.source.label if p.source else None}")
