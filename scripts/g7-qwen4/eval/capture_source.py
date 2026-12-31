#!/usr/bin/env python3
"""Capture the G7 base revision and complete working-tree diff without committing."""

import hashlib
import json
from pathlib import Path
import subprocess

ROOT = Path("/home/matt/ninfer-lab/src/qwen4-g7-opt")
OUT = Path("/home/matt/ninfer-lab/evidence/qwen4-intel-speed-20261230/source")


def git(*args, check=True):
    result = subprocess.run(["git", *args], cwd=ROOT, capture_output=True)
    if check and result.returncode != 0:
        raise RuntimeError(result.stderr.decode(errors="replace"))
    return result


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    head = git("rev-parse", "HEAD").stdout.decode().strip()
    status = git("status", "--short").stdout
    tracked_files = git("diff", "--name-only").stdout.decode().splitlines()
    untracked_files = git("ls-files", "--others", "--exclude-standard").stdout.decode().splitlines()
    (OUT / "source-head.txt").write_text(head + "\n")
    (OUT / "source-status.txt").write_bytes(status)
    with (OUT / "source-changes.patch").open("wb") as patch:
        patch.write(git("diff", "--binary").stdout)
        for name in untracked_files:
            result = git("diff", "--binary", "--no-index", "/dev/null", name, check=False)
            if result.returncode not in (0, 1):
                raise RuntimeError(result.stderr.decode(errors="replace"))
            patch.write(result.stdout)
    files = sorted(set(tracked_files + untracked_files))
    records = [{"path": name, "sha256": sha256(ROOT / name)} for name in files]
    (OUT / "source-files.json").write_text(json.dumps(records, indent=2) + "\n")
    summary = {
        "head": head,
        "tracked_files": tracked_files,
        "untracked_files": untracked_files,
        "patch": str(OUT / "source-changes.patch"),
        "patch_sha256": sha256(OUT / "source-changes.patch"),
        "capture_script_sha256": sha256(Path(__file__)),
    }
    (OUT / "capture-summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
