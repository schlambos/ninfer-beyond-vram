#!/usr/bin/env python3
"""Offline check of the probes against a fake NInfer server: python3 tools/hy4_t6/test_probes.py

The fake server answers with the shapes the real one does (SSE deltas, a usage chunk, a [DONE]
terminator, a tool call with an emitted id, log-probability entries, /stats JSON). The probes must
parse them, must return the tool call under the id the server emitted, close every socket and file
cleanly (run with PYTHONWARNINGS=error::ResourceWarning), fail cleanly on connection refusal, and
keep plain/drafted parity captures in separate directories.
"""
from __future__ import annotations

import contextlib
import io
import json
import socket
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import probes


def sse(chunks, usage, finish):
    out = []
    for delta in chunks:
        choice = {"index": 0, "delta": {k: v for k, v in delta.items() if k != "logprobs"}}
        if "logprobs" in delta:
            choice["logprobs"] = delta["logprobs"]
        out.append("data: " + json.dumps({"choices": [choice]}) + "\n\n")
    out.append("data: " + json.dumps({"choices": [{"index": 0, "delta": {},
                                                   "finish_reason": finish}],
                                      "usage": usage}) + "\n\n")
    out.append("data: [DONE]\n\n")
    return "".join(out).encode()


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *args):
        pass

    def _send(self, payload, content_type):
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Connection", "close")
        self.end_headers()
        self.close_connection = True
        try:
            self.wfile.write(payload)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def do_GET(self):
        if self.path == "/stats":
            doc = {"object": "ninfer.stats", "model": "fake-hy4", "uptime_seconds": 12.5,
                   "experts": {"transferred_bytes": 1000, "miss_read_bytes": 500},
                   "counters": {"committed_decode_tokens": 4, "decode_rounds": 2}}
            self._send(json.dumps(doc).encode(), "application/json")
            return
        self._send(b"{}", "application/json")

    def do_POST(self):
        length = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(length) or b"{}")
        self.close_connection = True
        messages = body.get("messages", [])
        last = messages[-1]["role"] if messages else "user"
        text = " ".join(m.get("content") or "" for m in messages)
        usage = {"prompt_tokens": 517, "completion_tokens": 8, "total_tokens": 525,
                 "prompt_tokens_details": {"cached_tokens": 0},
                 "completion_tokens_details": {"reasoning_tokens": 0}}
        chunks, finish = [{"content": "The capital of Australia is Canberra, and the capital of "
                                      "South Korea is Seoul."}], "stop"
        if body.get("tools") and last == "user":
            chunks = [{"tool_calls": [{"index": 0, "id": "call_emitted_1234", "type": "function",
                                       "function": {"name": "get_weather",
                                                    "arguments": "{\"city\":\"Paris\"}"}}]}]
            finish = "tool_calls"
        elif last == "tool":
            chunks = [{"content": "It's currently 14°C in Paris, partly cloudy."}]
            usage["prompt_tokens_details"]["cached_tokens"] = 209
        elif "exactly OK" in text:
            chunks = [{"content": "OK"}]
        elif "ocean tides" in text:
            chunks = [{"content": f"tide {i} "} for i in range(40)]
            finish = "length"
        elif "expression parser" in text or "exprparser" in text:
            chunks = [{"reasoning_content": "thinking " * 8},
                      {"content": "```python\ndef evaluate(s):\n    return 1.0\n```\n"},
                      {"content": "```python\nimport unittest\nclass T(unittest.TestCase):\n"
                                  "    def test_x(self):\n        self.assertEqual(1, 1)\n```\n"}]
            usage["completion_tokens"] = 8192
            usage["completion_tokens_details"]["reasoning_tokens"] = 6144
            finish = "length"
        elif "Question" in text or "station" in text or "ORION" in text:
            chunks = [{"content": "nominal"}]
            usage["prompt_tokens_details"]["cached_tokens"] = 39 if "project code" in text else 0
        if body.get("logprobs"):
            top_n = min(int(body.get("top_logprobs", 2)), 2)
            full_top = [{"token": "abc", "logprob": -0.1, "bytes": [97, 98, 99]},
                        {"token": "abd", "logprob": -2.0, "bytes": [97, 98, 100]},
                        {"token": "abe", "logprob": -3.0, "bytes": [97, 98, 101]}][:top_n]
            chunks = [{"content": "abc", "logprobs": {"content": [
                {"token": "abc", "logprob": -0.1, "top_logprobs": full_top}]}}]
        payload = sse(chunks, usage, finish)
        self._send(payload, "text/event-stream")


class CleanServer(ThreadingHTTPServer):
    daemon_threads = True
    block_on_close = False


class ProbeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = CleanServer(("127.0.0.1", 0), Handler)
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()
        cls.base = f"http://127.0.0.1:{cls.server.server_port}"
        cls.tmp = tempfile.TemporaryDirectory(prefix="probes-test-")
        cls.dir = cls.tmp.name

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.thread.join(timeout=5)
        cls.server.server_close()
        cls.tmp.cleanup()

    def test_functional_probe(self):
        out = probes.run_functional(self.base, self.dir)
        self.assertTrue(out["streaming"]["ok"])
        self.assertTrue(out["streaming"]["sse_ok"])
        self.assertTrue(out["streaming"]["done"])
        self.assertGreater(out["streaming"]["chunks"], 0)
        self.assertTrue(out["tool_roundtrip"]["call_ok"])
        self.assertEqual(out["tool_roundtrip"]["emitted_id"], "call_emitted_1234")
        self.assertTrue(out["tool_roundtrip"]["id_returned_verbatim"])
        self.assertTrue(out["tool_roundtrip"]["roundtrip_ok"])
        self.assertEqual(out["tool_roundtrip"]["turn2_cached_tokens"], 209)
        self.assertTrue(out["cancellation"]["ok"])
        self.assertGreaterEqual(out["cancellation"]["aborted_after_chunks"], 6)
        self.assertIsNotNone(out["cancellation"]["post_cancel_first_token_s"])
        for key in ("prefix_517_single_message", "prefix_system_message", "prefix_two_turn",
                    "prefix_long_document", "short_after_long"):
            self.assertIn(key, out)
        self.assertEqual(out["prefix_two_turn"]["turn2_cached_tokens"], 39)
        with open(Path(self.dir) / "stats-after.json") as f:
            st = json.load(f)
        self.assertEqual(st["object"], "ninfer.stats")

    def test_a_missing_tool_id_fails_the_probe(self):
        original = probes.chat_stream

        def no_id(base, messages, **kw):
            r = original(base, messages, **kw)
            for call in r["tool_calls"]:
                call["id"] = ""
            return r
        probes.chat_stream = no_id
        try:
            out = probes.run_functional(self.base, str(Path(self.dir) / "no-id"))
        finally:
            probes.chat_stream = original
        self.assertFalse(out["tool_roundtrip"]["id_returned_verbatim"])
        self.assertFalse(out["tool_roundtrip"]["roundtrip_ok"])

    def test_parser_probe_keeps_the_budget_and_reports_latency(self):
        tmp = tempfile.TemporaryDirectory(prefix="probes-parser-")
        self.addCleanup(tmp.cleanup)
        tasks = Path(tmp.name) / "tasks.py"
        tasks.write_text(
            "import re, subprocess, sys, tempfile, os\n"
            "PARSER = 'Write a Python arithmetic expression parser as exprparser'\n"
            "HIDDEN = 'import unittest'\n"
            "def grade_parser(text):\n"
            "    blocks = re.findall(r'```(?:python)?\\n(.*?)```', text, re.S)\n"
            "    return len(blocks) >= 2, f'{len(blocks)} blocks'\n")
        out = probes.run_parser(self.base, tmp.name, str(tasks))
        self.assertEqual(out["max_tokens"], 8192)
        self.assertEqual(out["finish_reason"], "length")
        self.assertEqual(out["reasoning_tokens"], 6144)
        self.assertTrue(out["grade_ok"])
        self.assertTrue(out["sse_ok"])
        self.assertTrue(out["done"])

    def test_parity_modes_separate_dirs_and_top_logprobs(self):
        base_dir = Path(self.dir) / "parity-modes"
        probes.run_parity(self.base, str(base_dir), "plain", top_logprobs=2)
        probes.run_parity(self.base, str(base_dir), "drafted", top_logprobs=2)
        for mode in ("plain", "drafted"):
            mdir = base_dir / mode
            with open(mdir / "parity-code.jsonl") as f:
                rows = [json.loads(l) for l in f]
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["position"], 0)
            self.assertEqual(len(rows[0]["top"]), 2)
            self.assertTrue(all(isinstance(t["id"], int) for t in rows[0]["top"]))
            with open(mdir / "parity-ids.json") as f:
                ids = json.load(f)
            self.assertEqual(len(ids), 2)
            for fname in ("stats-before.json", "stats-after.json", "parity-meta.json"):
                self.assertTrue((mdir / fname).exists(), (mode, fname))
            with open(mdir / "parity-meta.json") as f:
                meta = json.load(f)
            self.assertEqual(meta["mode"], mode)
            self.assertEqual(meta["top_logprobs"], 2)
        # Custom top_logprobs value flows into the request body (fake server caps at 3, asks 3).
        r = probes.chat_stream(self.base, [{"role": "user", "content": "hi"}], logprobs=True,
                               top_logprobs=3)
        self.assertEqual(r["top_logprobs_requested"], 3)

    def test_stats_and_cli_argument_parsing(self):
        out_dir = str(Path(self.dir) / "stats-cli")
        self.assertEqual(probes.main(["--base", self.base, "stats", "--out", out_dir]), 0)
        with open(Path(out_dir) / "stats.json") as f:
            self.assertEqual(json.load(f)["object"], "ninfer.stats")
        # Invalid --top-logprobs is rejected by argument parsing without touching a server.
        with contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit) as ctx:
                probes.main(["--base", "http://127.0.0.1:1", "parity", "--out", out_dir,
                             "--top-logprobs", "21"])
        self.assertEqual(ctx.exception.code, 2)

    def test_connection_refusal_fails_cleanly_without_server(self):
        # Bind then close an ephemeral port so nothing is listening on it.
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
        s.close()
        dead_base = f"http://127.0.0.1:{port}"
        with self.assertRaises(probes.ProbeError) as ctx:
            probes.chat_stream(dead_base, [{"role": "user", "content": "hi"}], max_tokens=4)
        self.assertIn(str(port), str(ctx.exception))
        self.assertIn("private", str(ctx.exception))

        err_buf = io.StringIO()
        with contextlib.redirect_stderr(err_buf):
            rc = probes.main(["--base", dead_base, "parity", "--out",
                              str(Path(self.dir) / "dead"), "--mode", "plain"])
        self.assertEqual(rc, 2)
        msg = err_buf.getvalue()
        self.assertIn("PROBE FAILED", msg)
        self.assertNotIn("Traceback", msg)


if __name__ == "__main__":
    unittest.main(verbosity=2)
