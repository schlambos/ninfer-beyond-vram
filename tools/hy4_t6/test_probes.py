#!/usr/bin/env python3
"""Offline check of the probes against a fake NInfer server: python3 tools/hy4_t6/test_probes.py

The fake server answers with the shapes the real one does (SSE deltas, a usage chunk, a [DONE]
terminator, a tool call with an emitted id, log-probability entries). The probes must parse them,
must return the tool call under the id the server emitted, and must record what the server did.
"""
from __future__ import annotations

import json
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

    def do_POST(self):
        length = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(length) or b"{}")
        if self.path == "/tokenize":
            payload = json.dumps({"tokens": [1, 2, 3]}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
            return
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
            chunks = [{"content": "abc", "logprobs": {"content": [
                {"token": "abc", "logprob": -0.1,
                 "top_logprobs": [{"token": "abc", "logprob": -0.1, "bytes": [97, 98, 99]},
                                  {"token": "abd", "logprob": -2.0, "bytes": [97, 98, 100]}]}]}}]
        payload = sse(chunks, usage, finish)
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        try:
            self.wfile.write(payload)
        except BrokenPipeError:
            pass


class ProbeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()
        cls.base = f"http://127.0.0.1:{cls.server.server_port}"
        cls.dir = tempfile.mkdtemp(prefix="probes-")

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()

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

    def test_a_missing_tool_id_fails_the_probe(self):
        # The probe must not fall back to an invented id: a server that emits none fails.
        original = probes.chat_stream

        def no_id(base, messages, **kw):
            r = original(base, messages, **kw)
            for call in r["tool_calls"]:
                call["id"] = ""
            return r
        probes.chat_stream = no_id
        try:
            out = probes.run_functional(self.base, self.dir)
        finally:
            probes.chat_stream = original
        self.assertFalse(out["tool_roundtrip"]["id_returned_verbatim"])
        self.assertFalse(out["tool_roundtrip"]["roundtrip_ok"])

    def test_parser_probe_keeps_the_budget_and_reports_latency(self):
        tasks = Path(self.dir) / "tasks.py"
        tasks.write_text(
            "import re, subprocess, sys, tempfile, os\n"
            "PARSER = 'Write a Python arithmetic expression parser as exprparser'\n"
            "HIDDEN = 'import unittest'\n"
            "def grade_parser(text):\n"
            "    blocks = re.findall(r'```(?:python)?\\n(.*?)```', text, re.S)\n"
            "    return len(blocks) >= 2, f'{len(blocks)} blocks'\n")
        out = probes.run_parser(self.base, self.dir, str(tasks))
        self.assertEqual(out["max_tokens"], 8192)
        self.assertEqual(out["finish_reason"], "length")
        self.assertEqual(out["reasoning_tokens"], 6144)
        self.assertTrue(out["grade_ok"])
        self.assertTrue(out["sse_ok"])
        self.assertTrue(out["done"])

    def test_parity_capture_writes_rows_with_shared_ids(self):
        probes.run_parity(self.base, self.dir, "plain")
        rows = [json.loads(l) for l in open(Path(self.dir) / "parity-code.jsonl")]
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["position"], 0)
        self.assertEqual(len(rows[0]["top"]), 2)
        self.assertTrue(all(isinstance(t["id"], int) for t in rows[0]["top"]))
        ids = json.load(open(Path(self.dir) / "parity-ids.json"))
        self.assertEqual(len(ids), 2)


if __name__ == "__main__":
    unittest.main(verbosity=2)
