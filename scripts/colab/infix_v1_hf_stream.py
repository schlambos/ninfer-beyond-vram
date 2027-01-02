"""Feed the InfiX streaming converter from a pinned HF revision with bounded staging.

Use a dedicated scratch directory: the converter removes consumed shards. The header
pass uses sparse files for planning only. Payload reads always await a verified file.
"""
import argparse
import concurrent.futures as futures
import hashlib
import json
from pathlib import Path
import re
import struct
import subprocess
import sys
import time

import infix_v1_convert_streaming as driver


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--snapshot", type=Path, required=True,
                        help="HF revision API JSON with blobs=true")
    parser.add_argument("--model", type=Path, required=True,
                        help="scratch directory with index, configs and tokenizer")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    root = args.model.resolve()
    repo = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(repo))
    from tools.convert.infix_v1 import source_tensors, text_config
    from tools.convert.sources import safetensors

    manifest = json.loads(args.snapshot.read_text())
    revision = manifest["sha"]
    if not re.fullmatch("[a-f0-9]{40}", revision):
        raise ValueError("expected a pinned revision")
    files = {x["rfilename"]: x for x in manifest["siblings"]}
    base = safetensors.SafetensorsSource(root)
    owners = source_tensors(text_config(base.config))
    order = list(dict.fromkeys(base.weight_map[k] for keys in owners.values() for k in keys))
    if set(order) != set(base.weight_map.values()):
        raise ValueError("unexpected shard in index")
    for path in order:
        if path.parent != root or not re.fullmatch(r"model-\d+-of-\d+\.safetensors", path.name):
            raise ValueError("unexpected shard path")
    print("InfiX-ai/InfiX-V1-preview", revision, len(order), "shards", flush=True)
    start = time.monotonic()

    def fetch(path, target, *extra):
        url = f"https://huggingface.co/InfiX-ai/InfiX-V1-preview/resolve/{revision}/{path.name}"
        subprocess.run(["curl", "-fsSL", "--retry", "8", "--retry-all-errors",
                        "--speed-limit", "1024", "--speed-time", "60", *extra,
                        "-o", str(target), url], check=True)

    def header(path):
        size = files[path.name]["size"]
        if path.is_symlink():
            raise ValueError("expected a private staging directory")
        if path.exists():
            if path.stat().st_size == size:
                return
            raise ValueError(f"unexpected file {path}")
        tmp = path.with_suffix(".header")
        fetch(path, tmp, "-r", "0-65535", "--max-filesize", "65536")
        with tmp.open("r+b") as f:
            if struct.unpack("<Q", f.read(8))[0] + 8 > tmp.stat().st_size:
                raise ValueError(f"header too long in {path}")
            f.truncate(size)
        tmp.replace(path)

    def valid(path, meta):
        if not path.exists() or path.stat().st_size != meta["size"]:
            return False
        if path.stat().st_blocks * 512 < meta["size"]:
            return False
        with path.open("rb") as f:
            return hashlib.file_digest(f, "sha256").hexdigest() == meta["lfs"]["sha256"]

    def download(path):
        meta = files[path.name]
        if not valid(path, meta):
            tmp = path.with_suffix(".download")
            for attempt in range(3):
                fetch(path, tmp)
                if valid(tmp, meta):
                    with path.open("rb") as planned, tmp.open("rb") as actual:
                        prefix = actual.read(8)
                        length = struct.unpack("<Q", prefix)[0]
                        if planned.read(length + 8) != prefix + actual.read(length):
                            raise ValueError(f"header changed since planning: {path}")
                    tmp.replace(path)
                    break
            else:
                raise IOError(f"invalid download {path}")
        print(f"{time.monotonic()-start:.1f}s {path.name} {meta['size']} SHA256 OK", flush=True)

    with futures.ThreadPoolExecutor(8) as pool:
        waiting = {}
        def schedule(begin):
            for path in order[begin:begin + 12]:
                if path not in waiting:
                    waiting[path] = pool.submit(download, path)

        class StreamingSource(safetensors.SafetensorsSource):
            def _file(self, path):
                if path not in self._fds:
                    schedule(order.index(path))
                    waiting[path].result()
                return super()._file(path)

        list(pool.map(header, order))
        schedule(0)
        driver.main(["--repo-root", str(repo), "--model", str(root), "--out", str(args.out),
                     "--name", "InfiX-V1-preview"], source_type=StreamingSource, revision=revision)


if __name__ == "__main__":
    main()
