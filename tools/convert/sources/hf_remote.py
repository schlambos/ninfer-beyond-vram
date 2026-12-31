"""A Hugging Face safetensors release read by byte range, with a bounded tensor cache.

The G7 conversion of Agnes 3.1 Flash reads about 55 GiB of BF16 source while the host has
about 31 GiB free, so the shards are never downloaded whole. Each tensor is fetched by one
HTTP range request when the converter first asks for it and kept in memory until the byte
budget evicts it, which for the converter's layer-by-layer order means each tensor is read
from the hub once.

The reader, the index and the header parser are tools/convert/fetch_tensors.py's; this
module only gives them the interface tools/convert/sources/safetensors.py's SafetensorsSource
has, so a remote release converts exactly like a local one.
"""

from __future__ import annotations

from collections import OrderedDict
import json
from math import prod
from pathlib import Path
import sys

import torch

from ..fetch_tensors import INDEX, _hub_get, _header, hub_reader
from .safetensors import _DTYPES, TensorInfo


class RemoteSafetensorsSource:
    """SafetensorsSource's interface over a repository and revision."""

    def __init__(self, repo: str, revision: str, root, *, cache_bytes: int = 8 << 30) -> None:
        self.repo, self.revision = repo, revision
        self.path = f"hf://{repo}@{revision}"
        self.root = Path(root)
        config_path = self.root / "config.json"
        self.config = json.loads(config_path.read_text()) if config_path.is_file() else {}
        self._read = hub_reader(repo, revision)
        data = json.loads(_hub_get(repo, revision, INDEX))
        self.weight_map = dict(data["weight_map"])
        self._headers: dict[str, dict[str, TensorInfo]] = {}
        self._cache: OrderedDict[str, torch.Tensor] = OrderedDict()
        self._cache_bytes = 0
        self.cache_bytes = cache_bytes
        self.bytes_read = 0
        self.fetches = 0
        self._reported = 0

    # --- headers -------------------------------------------------------------------------

    def _header(self, file: str) -> dict[str, TensorInfo]:
        if file not in self._headers:
            base, header = _header(self._read, file)
            result = {}
            for name, item in header.items():
                if name == "__metadata__":
                    continue
                begin, end = item["data_offsets"]
                result[name] = TensorInfo(
                    Path(file), tuple(item["shape"]), item["dtype"], base + begin, end - begin
                )
            self._headers[file] = result
        return self._headers[file]

    def has(self, name: str) -> bool:
        return name in self.weight_map

    def describe(self, name: str) -> TensorInfo:
        try:
            return self._header(self.weight_map[name])[name]
        except KeyError as error:
            raise ValueError(f"{self.path}: missing source tensor {name!r}") from error

    # --- values --------------------------------------------------------------------------

    def _tensor(self, name: str, info: TensorInfo) -> torch.Tensor:
        cached = self._cache.get(name)
        if cached is not None:
            self._cache.move_to_end(name)
            return cached
        raw = self._read(self.weight_map[name], info.offset, info.offset + info.bytes)
        if len(raw) != info.bytes:
            raise ValueError(f"{name}: short source read")
        self.bytes_read += info.bytes
        self.fetches += 1
        try:
            dtype, word_bytes = _DTYPES[info.dtype]
        except KeyError as error:
            raise ValueError(f"{name}: unsupported source dtype {info.dtype}") from error
        if info.bytes != prod(info.shape) * word_bytes:
            raise ValueError(f"{name}: source byte count disagrees with shape/dtype")
        tensor = torch.frombuffer(bytearray(raw), dtype=dtype)
        self._cache[name] = tensor
        self._cache_bytes += info.bytes
        while self._cache_bytes > self.cache_bytes and len(self._cache) > 1:
            _, evicted = self._cache.popitem(last=False)
            self._cache_bytes -= evicted.numel() * evicted.element_size()
        if self.bytes_read - self._reported >= (4 << 30):
            self._reported = self.bytes_read
            print(
                f"  fetched {self.bytes_read / 2**30:.1f} GiB in {self.fetches} tensors, "
                f"cache {self._cache_bytes / 2**30:.1f} GiB",
                file=sys.stderr, flush=True,
            )
        return tensor

    def read_flat(self, name: str, begin: int = 0, end: int | None = None) -> torch.Tensor:
        info = self.describe(name)
        elements = prod(info.shape)
        end = elements if end is None else end
        if not 0 <= begin <= end <= elements:
            raise ValueError(
                f"{name}: source element range [{begin},{end}) exceeds {info.shape}"
            )
        if begin == end:
            return torch.empty(0, dtype=_DTYPES[info.dtype][0])
        return self._tensor(name, info)[begin:end]

    def close(self) -> None:
        self._cache.clear()
        self._cache_bytes = 0

    def __enter__(self) -> "RemoteSafetensorsSource":
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.close()
