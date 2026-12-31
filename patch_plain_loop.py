"""One-off patch: plain (adapter-free) loop visits in the qwen4_exp engine.

Agnes 3.1 Flash stores layers 16-19 once and runs them three times, with no entry, mixer,
low-rank update or LoopCD: the checkpoint itself is the expanded 48-layer model. The loop
component's visit machinery (TextConfig::visits, visit plans, per-visit states, expert layers
served once per stored layer) is exactly what such a model needs, but apply_loop's entry
rewrites the stack from the anchor, which is not Agnes's forward. A loop config that names
"plain": true therefore builds the same visits and runs none of the adapter's work.
"""
from pathlib import Path

config_h = Path("src/models/qwen4_exp/config.h")
s = config_h.read_text()
old = """    // Visit v runs stored layer visits[v].layer in pass visits[v].pass (0 outside the core).
    std::vector<qwen3_5::LoopVisit> visits;"""
new = """    // A plain loop: the visits run the stored layers with none of the adapter's work (no
    // entry, mixers, low-rank updates or LoopCD), for a checkpoint that is itself the expanded
    // model (Agnes 3.1 Flash's three visits to its middle four layers).
    bool plain = false;
    // Visit v runs stored layer visits[v].layer in pass visits[v].pass (0 outside the core).
    std::vector<qwen3_5::LoopVisit> visits;"""
assert s.count(old) == 1, "config.h"
config_h.write_text(s.replace(old, new))

config_cpp = Path("src/models/qwen4_exp/config.cpp")
s = config_cpp.read_text()
old = """    loop.cd_reference_first = options.cd_reference == LoopCdReference::Artifact
                                  ? reference == "first"
                                  : options.cd_reference == LoopCdReference::First;"""
new = """    if (value.contains("plain")) {
        if (!value.at("plain").is_boolean()) { throw ArtifactError("loop plain must be boolean"); }
        loop.plain = value.at("plain").get<bool>();
    }
    if (loop.plain && loop.cd_omega != 0) {
        throw ArtifactError("a plain loop takes no LoopCD weight");
    }
    loop.cd_reference_first = options.cd_reference == LoopCdReference::Artifact
                                  ? reference == "first"
                                  : options.cd_reference == LoopCdReference::First;"""
assert s.count(old) == 1, "config.cpp placement"
s = s.replace(old, new)
# cd_omega is computed after cd_reference_first; force it off for a plain loop there instead.
old_cd = """    } else {
        loop.cd_omega = loop.passes >= 3 ? cd.at("omega").get<float>() : 0.0F;
    }"""
new_cd = """    } else {
        loop.cd_omega = loop.passes >= 3 ? cd.at("omega").get<float>() : 0.0F;
    }
    if (loop.plain) { loop.cd_omega = 0; }"""
assert s.count(old_cd) == 1, "config.cpp cd"
s = s.replace(old_cd, new_cd)
# The plain check above reads cd_omega before it is set; drop that early check.
old_check = """    if (loop.plain && loop.cd_omega != 0) {
        throw ArtifactError("a plain loop takes no LoopCD weight");
    }
"""
assert s.count(old_check) == 1, "config.cpp early check"
s = s.replace(old_check, "")
config_cpp.write_text(s)

model_cpp = Path("src/models/qwen4_exp/model.cpp")
s = model_cpp.read_text()
old = """    if (config.loop) {
        weights.loop = bind_loop(b, config, 0, tensor_parallel ? &shares[0] : nullptr);
    }"""
new = """    if (config.loop && !config.loop->plain) {
        weights.loop = bind_loop(b, config, 0, tensor_parallel ? &shares[0] : nullptr);
    } else if (config.loop) {
        // A plain loop stores no adapter weights; its visits run the stored layers as they are.
        weights.loop = LoopWeights{};
    }"""
assert s.count(old) == 1, "model.cpp"
model_cpp.write_text(s.replace(old, new))

executor_cpp = Path("src/models/qwen4_exp/executor.cpp")
s = executor_cpp.read_text()
old = """        const LoopConfig& loop        = *config.loop;
        const qwen3_5::LoopVisit visit = loop.visits[v];
        if (visit.layer < loop.core_begin || visit.layer >= loop.coda_end) { return std::nullopt; }"""
new = """        const LoopConfig& loop        = *config.loop;
        const qwen3_5::LoopVisit visit = loop.visits[v];
        if (loop.plain) {
            // No entry, mixer, update or LoopCD: the visit runs its stored layer on the stack
            // the previous visit left, with states of its own.
            VisitPlan out;
            out.pass = visit.pass;
            return out;
        }
        if (visit.layer < loop.core_begin || visit.layer >= loop.coda_end) { return std::nullopt; }"""
assert s.count(old) == 1, "executor.cpp"
executor_cpp.write_text(s.replace(old, new))

print("patched the engine for plain loop visits")
