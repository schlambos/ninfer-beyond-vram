#!/usr/bin/env python3
"""Build focused AW1 M3 gates against the final release libraries, reusing the existing link templates."""
import os
import pathlib
import subprocess
import sys

R = pathlib.Path("/home/matt/ninfer-lab/src/glimmer-aw1-m3")
B = pathlib.Path("/home/matt/ninfer-lab/build/glimmer-m3")
OLD = pathlib.Path("/home/matt/ninfer-lab/build/glimmer-test")
O = pathlib.Path("/home/matt/ninfer-lab/evidence") / pathlib.Path(
    subprocess.check_output(["cat", "/home/matt/ninfer-lab/evidence/LATEST-GLIMMER-M3.txt"], text=True).strip()
).name / "manual-tests"
O.mkdir(parents=True, exist_ok=True)
INC = [
    f"-I{R}/include", f"-I{R}/src", f"-I{R}/third_party",
    f"-I{R}/third_party/ggml-quants/src",
    "-isystem", "/usr/local/cuda-13.4/targets/x86_64-linux/include",
    "-isystem", "/usr/local/cuda-13.4/targets/x86_64-linux/include/cccl",
]
FLAGS = ["-DNINFER_SM89_FP8=1", "-DNINFER_SM8X_COMPAT=1", "-DNINFER_TIER_AMPERE=1",
         "-DUTF8PROC_STATIC", "-O3", "-DNDEBUG", "-std=gnu++20", "-Wimplicit-fallthrough",
         "-Werror=implicit-fallthrough", *INC]


def run(cmd, **kw):
    print("+", " ".join(str(x) for x in cmd)[:500], flush=True)
    subprocess.run([str(x) for x in cmd], check=True, **kw)


def compile_source(name, extra=None):
    src = R / "tests/models/muse_glimmer_aw1" / (name + ".cpp")
    obj = O / (name + ".o")
    run(["g++-13", *FLAGS, *(extra or []), "-c", src, "-o", obj])
    return obj


def link_from_template(target, obj, output):
    lines = subprocess.check_output(["ninja", "-C", str(OLD), "-t", "commands", target], text=True).splitlines()
    command = next(line for line in reversed(lines) if " -o tests/" in line and "g++-13" in line)
    old_obj = f"tests/CMakeFiles/{target}.dir/models/muse_glimmer_aw1/"
    # The object basename is the source basename in all existing AW1 targets.
    import re
    command = re.sub(r"tests/CMakeFiles/" + re.escape(target) + r"\.dir/\S+?\.cpp\.o", str(obj), command)
    command = command.replace(f"-o tests/{target}", f"-o {output}")
    command = re.sub(r"tests/CMakeFiles/" + re.escape(target) + r"\.dir/link\.d", str(O / (target + ".link.d")), command)
    print("+ link", target, flush=True)
    subprocess.run(command, shell=True, cwd=B, check=True, executable="/bin/bash")


host_obj = compile_source("host_rows_exact")
link_from_template("ninfer_aw1_host_rows_exact", host_obj, O / "ninfer_aw1_host_rows_exact")
for name in ["q4k_tiled_test", "q4k_layout_test", "q4k_restore_test"]:
    obj = compile_source(name, ["-mavx2", "-mfma", "-mf16c", "-mavxvnni", "-ffp-contract=off"])
    link_from_template("ninfer_aw1_q4k_tiled_test", obj, O / ("ninfer_aw1_" + name))
run(["g++-13", "-O2", "-std=c++20", f"-I{R}/include", f"-I{R}/src",
     R / "tests/models/muse_glimmer_aw1/tree_cap_test.cpp", "-o", O / "ninfer_aw1_tree_cap_test"])
print("MANUAL_TEST_BUILD_OK", O)
