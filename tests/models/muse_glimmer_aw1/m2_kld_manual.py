#!/usr/bin/env python3
"""Link the diagnostic-only M2 scorer against the clean M2 release objects, replacing just the
sequence_core translation unit that instantiates SequenceCore<MuseGlimmerInstance>."""
import pathlib
import shlex
import shutil
import subprocess

R = pathlib.Path("/home/matt/ninfer-lab/src/glimmer-m2-kld")
B = pathlib.Path("/home/matt/ninfer-lab/build/glimmer-m2-release")
E = pathlib.Path(subprocess.check_output(["cat", "/home/matt/ninfer-lab/evidence/LATEST-GLIMMER-M3.txt"], text=True).strip())
O = E / "m2-kld"
O.mkdir(parents=True, exist_ok=True)


def run(cmd, **kw):
    print("+", str(cmd)[:600], flush=True)
    subprocess.run(cmd, check=True, **kw)


def commands(target):
    return subprocess.check_output(["ninja", "-C", str(B), "-t", "commands", target], text=True).splitlines()


# Compile with the exact release command, changing only source/output paths and dropping depfiles.
line = next(x for x in commands("ninfer-perplexity") if "sequence_core.cpp" in x and " -c " in x)
args = shlex.split(line)
out = []
i = 0
while i < len(args):
    a = args[i]
    if a in ("-MD",):
        i += 1
        continue
    if a in ("-MT", "-MF", "-o"):
        i += 2
        if a == "-o":
            out += ["-o", str(O / "sequence_core.cpp.o")]
        continue
    if a == "-c":
        out += ["-c", str(R / "src/runtime/engine/sequence_core.cpp")]
        i += 2
        continue
    out.append(a.replace("/home/matt/ninfer-lab/src/glimmer-aw1-m2", str(R)))
    i += 1
run(out, cwd=B)

archive = O / "libninfer_engine.a"
shutil.copyfile(B / "src/runtime/libninfer_engine.a", archive)
members = subprocess.check_output(["ar", "t", str(archive)], text=True).splitlines()
member = next(x for x in members if "sequence_core" in x)
run(["ar", "d", str(archive), member])
print("removed archive member", member)

for target, output in [("ninfer-perplexity", "ninfer-perplexity"), ("ninfer", "ninfer")]:
    line = next(x for x in reversed(commands(target)) if "g++-13" in x and " -o apps/" in x)
    line = line.replace(f"-o apps/{target}", f"-o {O / output}")
    line = line.replace("src/runtime/libninfer_engine.a", f"{O / 'sequence_core.cpp.o'} {archive}")
    run(line, cwd=B, shell=True, executable="/bin/bash")

for name in ["ninfer", "ninfer-perplexity"]:
    run(["sha256sum", str(O / name)])
print("M2_DIAGNOSTIC_LINK_OK", O)
