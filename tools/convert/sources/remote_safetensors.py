"""A Hugging Face release's safetensors read by byte range, with a bounded rolling shard cache.

The interface is the one `sources.safetensors.SafetensorsSource` offers a converter adapter:
`path`, `root`, `config`, `weight_map`, `has`, `describe`, `read_flat` and `close`. Headers come
from the hub by byte range; a tensor's bytes are read from a shard the fetcher downloads once
(parallel 32 MiB ranges, retried) and keeps only while it is in use, so no release-sized cache
and no second artifact copy ever exists on disk.

Ported from tools/convert/xing4_1_flash.py (HubShardFetcher, LocalShard) for the Agnes 3.1 Pro
streaming conversion; the local directory supplies the config, index and frontend resources.
"""

from __future__ import annotations

from collections import OrderedDict
import concurrent.futures
import json
import os
from pathlib import Path
import struct
import threading
import time
import urllib.parse
import urllib.request

import torch

from .safetensors import TensorInfo, _DTYPES

CHUNK = 32 * 1024 * 1024


class _NoAuthOnRedirect(urllib.request.HTTPRedirectHandler):
    """The hub redirects file reads to its storage hosts: the token stays with the hub."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        new = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new is not None and urllib.parse.urlsplit(newurl).hostname != \
                urllib.parse.urlsplit(req.full_url).hostname:
            new.remove_header("Authorization")
        return new


class RemoteSafetensorsSource:
    def __init__(self, root: str | Path, repo: str, revision: str, rolling_dir: str | Path, *,
                 workers: int = 16, max_cached_bytes: int = 24 << 30,
                 config: dict | None = None, small_read_bytes: int = 4 << 20) -> None:
        self.path = Path(root)
        self.root = Path(root)
        self.repo = repo
        self.revision = revision
        self.base_url = f"https://huggingface.co/{repo}/resolve/{urllib.parse.quote(revision)}"
        self.config = json.loads((self.root / "config.json").read_text()) if config is None else config
        index = json.loads((self.root / "model.safetensors.index.json").read_text())
        self.weight_map = {name: Path(file) for name, file in index["weight_map"].items()}
        self.rolling_dir = Path(rolling_dir)
        self.rolling_dir.mkdir(parents=True, exist_ok=True)
        self.workers = workers
        self.max_cached_bytes = max_cached_bytes
        self.small_read_bytes = small_read_bytes
        self.bytes_read = 0
        self.bytes_downloaded = 0
        self.downloaded_by_file: dict[str, int] = {}
        self._headers: dict[str, dict[str, TensorInfo]] = {}
        self._sizes: dict[str, int] = {}
        self._cache: OrderedDict[str, Path] = OrderedDict()
        self._cache_bytes = 0
        self._lock = threading.Lock()
        self._file_locks: dict[str, threading.Lock] = {}
        self._local = threading.local()
        # Describe must never cost a round trip during preparation. The inspection pass already
        # saved every header and byte offset; use it when it names this exact revision.
        tensor_map = self.root / "tensor_map.json"
        if tensor_map.is_file():
            saved = json.loads(tensor_map.read_text())
            if saved.get("repo") == self.repo and saved.get("revision") == self.revision:
                for name, entry in saved["tensors"].items():
                    filename = entry["file"]
                    self._headers.setdefault(filename, {})[name] = TensorInfo(
                        Path(filename), tuple(entry["shape"]), entry["dtype"],
                        entry["offset"], entry["bytes"])
                for filename, info in saved["files"].items():
                    self._sizes[filename] = info["size"]
            else:
                self.warm_headers()
        else:
            self.warm_headers()

    # --- hub access ---------------------------------------------------------------------------
    def _open(self, url: str, byte_range: tuple[int, int] | None = None, method: str = "GET",
              timeout: int = 180):
        request = urllib.request.Request(url, method=method)
        if byte_range is not None:
            request.add_header("Range", f"bytes={byte_range[0]}-{byte_range[1] - 1}")
        if os.environ.get("HF_TOKEN") and urllib.parse.urlsplit(url).hostname == "huggingface.co":
            request.add_header("Authorization", f"Bearer {os.environ['HF_TOKEN']}")
        # One opener per worker thread; urllib handlers are not shared across threads.
        opener = getattr(self._local, "opener", None)
        if opener is None:
            opener = self._local.opener = urllib.request.build_opener(_NoAuthOnRedirect)
        return opener.open(request, timeout=timeout)

    def _url(self, filename: str) -> str:
        return f"{self.base_url}/{urllib.parse.quote(filename)}"

    def fetch_range(self, filename: str, begin: int, end: int, retries: int = 10) -> bytes:
        """The file's bytes [begin, end), fetched in 32 MiB pieces."""
        expected = end - begin
        out = bytearray(expected)
        pos = 0
        url = self._url(filename)
        while pos < expected:
            a = begin + pos
            b = min(end, a + CHUNK)
            want = b - a
            for attempt in range(retries):
                try:
                    with self._open(url, (a, b), timeout=180) as response:
                        buf = response.read()
                    if len(buf) != want:
                        raise OSError(f"{filename} [{a}:{b}]: got {len(buf)}/{want}")
                    out[pos:pos + want] = buf
                    self.bytes_downloaded += want
                    with self._lock:
                        self.downloaded_by_file[filename] = self.downloaded_by_file.get(filename, 0) + want
                    break
                except Exception:
                    if attempt + 1 == retries:
                        raise
                    time.sleep(min(30, 2 ** min(attempt, 4)))
            pos += want
        return bytes(out)

    def _header(self, filename: str) -> dict[str, TensorInfo]:
        if filename in self._headers:
            return self._headers[filename]
        url = self._url(filename)
        for attempt in range(8):
            try:
                with self._open(url, (0, 8), timeout=60) as response:
                    prefix = response.read()
                    content_range = response.headers.get("Content-Range", "")
                if len(prefix) != 8:
                    raise OSError(f"{filename}: short header prefix")
                total = int(content_range.rsplit("/", 1)[1]) if "/" in content_range else -1
                length = struct.unpack("<Q", prefix)[0]
                body = self.fetch_range(filename, 8, 8 + length)
                header = json.loads(body.decode("utf-8"))
                break
            except Exception:
                if attempt + 1 == 8:
                    raise
                time.sleep(min(20, 2 ** attempt))
        result = {}
        for name, item in header.items():
            if name == "__metadata__":
                continue
            begin, end = item["data_offsets"]
            result[name] = TensorInfo(Path(filename), tuple(item["shape"]), item["dtype"],
                                      8 + length + begin, end - begin)
        self._headers[filename] = result
        self._sizes[filename] = total
        return result

    def warm_headers(self) -> None:
        """Fetch every shard's header once, in parallel, so describe() reads memory."""
        import concurrent.futures

        files = sorted({path.name for path in self.weight_map.values()})
        with concurrent.futures.ThreadPoolExecutor(max_workers=16) as pool:
            for _ in pool.map(self._header, files):
                pass

    def file_size(self, filename: str) -> int:
        self._header(filename)
        return self._sizes[filename]

    # --- rolling shard cache ------------------------------------------------------------------
    def _download(self, filename: str, retries: int = 12) -> Path:
        dest = self.rolling_dir / filename
        expected = self.file_size(filename)
        if dest.exists() and dest.stat().st_size == expected:
            return dest
        part = dest.with_suffix(dest.suffix + ".part")
        hub_url = self._url(filename)
        started = time.perf_counter()
        workers = 1 if expected < (1 << 30) else self.workers
        ranges = [(off, min(expected, off + CHUNK)) for off in range(0, expected, CHUNK)]
        fd = os.open(part, os.O_CREAT | os.O_RDWR, 0o644)
        try:
            os.ftruncate(fd, expected)
            with self._open(hub_url, method="HEAD", timeout=60) as response:
                cdn_url = response.geturl()

            def fetch_chunk(span: tuple[int, int]) -> int:
                nonlocal cdn_url
                a, b = span
                want = b - a
                for attempt in range(retries):
                    try:
                        if attempt >= 2:
                            with self._open(hub_url, method="HEAD", timeout=60) as response:
                                cdn_url = response.geturl()
                        with self._open(cdn_url, (a, b), timeout=180) as response:
                            buf = response.read()
                        if len(buf) != want:
                            raise OSError(f"{filename} chunk {a}..{b}: got {len(buf)}/{want}")
                        view = memoryview(buf)
                        written = 0
                        while written < want:
                            n = os.pwrite(fd, view[written:], a + written)
                            if n <= 0:
                                raise OSError(f"short pwrite at {a + written}")
                            written += n
                        return want
                    except Exception as error:
                        if attempt + 1 == retries:
                            raise
                        wait = min(30, 2 ** min(attempt, 4))
                        print(f"  [retry {attempt + 1}/{retries}] {filename} {a}..{b}: {error}; "
                              f"sleep {wait}s", flush=True)
                        time.sleep(wait)
                raise RuntimeError("unreachable")

            with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
                got = sum(pool.map(fetch_chunk, ranges))
            if got != expected:
                raise OSError(f"{filename}: got {got} != {expected}")
            self.bytes_downloaded += got
            with self._lock:
                self.downloaded_by_file[filename] = self.downloaded_by_file.get(filename, 0) + got
            os.fdatasync(fd)
        finally:
            os.close(fd)
        part.rename(dest)
        seconds = time.perf_counter() - started
        print(f"  [fetch] {filename}: {expected / 2 ** 30:.3f} GiB in {seconds:.1f}s "
              f"({expected / 2 ** 20 / max(seconds, 1e-6):.1f} MiB/s)", flush=True)
        return dest

    def ensure(self, filename: str) -> Path:
        """The local path of `filename`, downloading it when it is not cached. One download per
        file: a prefetch thread and the reader must not race on the same shard."""
        with self._lock:
            if filename in self._cache:
                self._cache.move_to_end(filename)
                return self._cache[filename]
            file_lock = self._file_locks.setdefault(filename, threading.Lock())
        with file_lock:
            with self._lock:
                if filename in self._cache:
                    self._cache.move_to_end(filename)
                    return self._cache[filename]
            path = self._download(filename)
        size = path.stat().st_size
        with self._lock:
            if filename not in self._cache:
                self._cache[filename] = path
                self._cache_bytes += size
                while self._cache_bytes > self.max_cached_bytes and len(self._cache) > 1:
                    victim, victim_path = next(iter(self._cache.items()))
                    if victim == filename:
                        break
                    self._cache.pop(victim)
                    self._cache_bytes -= victim_path.stat().st_size
                    victim_path.unlink(missing_ok=True)
        return path

    def release(self, filename: str) -> None:
        """Drop a cached shard now (the caller has read everything it needs from it)."""
        with self._lock:
            path = self._cache.pop(filename, None)
            if path is not None:
                self._cache_bytes -= path.stat().st_size
                path.unlink(missing_ok=True)

    # --- SafetensorsSource interface ----------------------------------------------------------
    def has(self, name: str) -> bool:
        return name in self.weight_map

    def describe(self, name: str) -> TensorInfo:
        try:
            filename = self.weight_map[name].name
        except KeyError as error:
            raise ValueError(f"{self.path}: missing source tensor {name!r}") from error
        try:
            return self._header(filename)[name]
        except KeyError as error:
            raise ValueError(f"{self.path}: missing source tensor {name!r}") from error

    def read_flat(self, name: str, begin: int = 0, end: int | None = None) -> torch.Tensor:
        info = self.describe(name)
        elements = 1
        for dim in info.shape:
            elements *= dim
        end = elements if end is None else end
        if not 0 <= begin <= end <= elements:
            raise ValueError(f"{name}: source element range [{begin},{end}) exceeds {info.shape}")
        dtype, word_bytes = _DTYPES[info.dtype]
        if info.bytes != elements * word_bytes:
            raise ValueError(f"{name}: source byte count disagrees with shape/dtype")
        if begin == end:
            return torch.empty(0, dtype=dtype)
        count = (end - begin) * word_bytes
        if count <= self.small_read_bytes:
            # A probe (a method's preflight reads one value) does not justify a whole shard.
            offset = info.offset + begin * word_bytes
            raw = self.fetch_range(info.file.name, offset, offset + count)
            self.bytes_read += count
            return torch.frombuffer(bytearray(raw), dtype=dtype)
        path = self.ensure(info.file.name)
        fd = os.open(path, os.O_RDONLY)
        try:
            offset = info.offset + begin * word_bytes
            raw = bytearray(count)
            view = memoryview(raw)
            done = 0
            while done < count:
                chunk = os.pread(fd, min(count - done, 1 << 28), offset + done)
                if not chunk:
                    raise OSError(f"{path}:{name}: EOF at {done}/{count}")
                view[done:done + len(chunk)] = chunk
                done += len(chunk)
            if hasattr(os, "posix_fadvise"):
                os.posix_fadvise(fd, offset, count, os.POSIX_FADV_DONTNEED)
        finally:
            os.close(fd)
        self.bytes_read += count
        return torch.frombuffer(raw, dtype=dtype)

    def close(self) -> None:
        with self._lock:
            for path in self._cache.values():
                path.unlink(missing_ok=True)
            self._cache.clear()
            self._cache_bytes = 0

    def __enter__(self) -> "RemoteSafetensorsSource":
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.close()
