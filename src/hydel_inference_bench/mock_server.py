"""Local mock of an OpenAI-compatible streaming /v1/chat/completions server (CPU only, no external calls).

Simulates prefill (TTFT grows with prompt length and queued concurrency), token-by-token decode
(slows as concurrency rises), usage accounting, OpenRouter-style provider pinning and keepalive
comments, and fault injection: HTTP 503s, 429s, mid-stream errors, hangs (client timeout), and
empty streams. Never calls any external service.
"""

from __future__ import annotations

import argparse
import json
import random
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any


class MockState:
    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.lock = threading.Lock()
        self.inflight = 0
        self.peak_inflight = 0
        self.total = 0
        self.by_status: dict[str, int] = {}
        self.providers_seen: list[Any] = []
        self.models_seen: set[str] = set()
        self.prompt_chars: list[int] = []
        self.faulted_keys: set[str] = set()
        self.logical = 0

    def count(self, key: str) -> None:
        with self.lock:
            self.by_status[key] = self.by_status.get(key, 0) + 1


def make_handler(state: MockState):
    a = state.args

    class H(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args: Any) -> None:  # quiet
            pass

        def _json(self, status: int, obj: dict[str, Any]) -> None:
            data = json.dumps(obj).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self) -> None:
            if self.path.startswith("/__stats"):
                with state.lock:
                    self._json(200, {
                        "total": state.total, "peak_inflight": state.peak_inflight,
                        "by_status": state.by_status, "providers_seen": state.providers_seen[-5:],
                        "models_seen": sorted(state.models_seen),
                    })
            elif self.path.startswith("/v1/models"):
                self._json(200, {"data": [{"id": "mock"}]})
            else:
                self._json(404, {"error": "not found"})

        def do_POST(self) -> None:
            if not self.path.rstrip("/").endswith("/chat/completions"):
                self._json(404, {"error": "not found"})
                return
            n = int(self.headers.get("Content-Length") or 0)
            try:
                body = json.loads(self.rfile.read(n) or b"{}")
            except json.JSONDecodeError:
                self._json(400, {"error": "bad json"})
                return
            if a.require_auth and not (self.headers.get("Authorization") or "").startswith("Bearer "):
                state.count("401")
                self._json(401, {"error": {"message": "missing key", "code": 401}})
                return
            with state.lock:
                state.total += 1
                idx = state.total
                state.inflight += 1
                state.peak_inflight = max(state.peak_inflight, state.inflight)
                conc = state.inflight
                if body.get("provider") is not None:
                    state.providers_seen.append(body.get("provider"))
                state.models_seen.add(str(body.get("model")))
            try:
                self._serve(body, idx, conc)
            finally:
                with state.lock:
                    state.inflight -= 1

        def _serve(self, body: dict[str, Any], idx: int, conc: int) -> None:
            rng = random.Random(idx * 7919 + a.seed)
            fault = a.fault_every > 0 and idx % a.fault_every == 0
            if a.fault_once:
                # Fault each distinct request only on its first attempt, so a retry can recover.
                msgs = body.get("messages") or []
                key = str(body.get("model")) + "|" + (str(msgs[-1].get("content", ""))[:80] if msgs else str(idx))
                with state.lock:
                    if key in state.faulted_keys:
                        fault = False
                    else:
                        state.logical += 1
                        fault = a.fault_every > 0 and state.logical % a.fault_every == 0
                        if fault:
                            state.faulted_keys.add(key)
            kind = a.fault_kind if fault else None
            if kind == "503":
                state.count("503")
                self._json(503, {"error": {"message": "mock overloaded", "code": 503}})
                return
            if kind == "429":
                state.count("429")
                self._json(429, {"error": {"message": "mock rate limited", "code": 429}})
                return
            if kind == "hang":
                state.count("hang")
                time.sleep(a.hang_s)
                try:
                    self._json(504, {"error": "late"})
                except OSError:
                    pass
                return

            msgs = body.get("messages") or []
            chars = sum(len(str(m.get("content") or "")) for m in msgs)
            prompt_tokens = max(1, int(chars / a.chars_per_token))
            max_tokens = int(body.get("max_tokens") or body.get("max_completion_tokens") or 16)
            # ignore_eos behaviour: emit exactly max_tokens unless not requested.
            n_out = max_tokens

            provider = body.get("provider") or {}
            pinned = None
            if isinstance(provider, dict):
                only = provider.get("only") or provider.get("order")
                if only:
                    pinned = only[0]
            if a.require_pin and pinned != a.require_pin:
                state.count("pin_mismatch")
                self._json(404, {"error": {"message": f"mock: provider pin {pinned!r} != {a.require_pin!r}", "code": 404}})
                return

            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.end_headers()
            self.close_connection = True

            def send(obj: Any) -> None:
                self.wfile.write(b"data: " + json.dumps(obj).encode() + b"\n\n")
                self.wfile.flush()

            base = {"id": f"mock-{idx}", "object": "chat.completion.chunk", "model": body.get("model"),
                    "provider": (pinned.capitalize() if pinned else "MockProvider")}
            try:
                # Prefill: base + per-prompt-token + queueing penalty from other in-flight requests.
                ttft = a.base_ttft_ms / 1000 + prompt_tokens * a.prefill_ms_per_token / 1000
                ttft *= 1 + a.queue_penalty * max(0, conc - 1)
                ttft *= rng.uniform(0.9, 1.1)
                if a.keepalive and ttft > 0.05:
                    self.wfile.write(b": OPENROUTER PROCESSING\n\n")
                    self.wfile.flush()
                time.sleep(ttft)
                if kind == "empty":
                    state.count("empty")
                    send({**base, "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": "stop"}]})
                    self.wfile.write(b"data: [DONE]\n\n")
                    self.wfile.flush()
                    return
                send({**base, "choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": None}]})
                itl = a.itl_ms / 1000 * (1 + a.decode_penalty * max(0, conc - 1))
                for i in range(n_out):
                    if i > 0:
                        time.sleep(itl * rng.uniform(0.85, 1.15))
                    if kind == "stream_error" and i == max(1, n_out // 3):
                        state.count("stream_error")
                        send({"error": {"message": "mock mid-stream failure", "code": 502}, "choices": []})
                        return
                    send({**base, "choices": [{"index": 0, "delta": {"content": f"tok{i} "}, "finish_reason": None}]})
                final = {**base, "choices": [{"index": 0, "delta": {}, "finish_reason": "length"}]}
                if a.send_usage:
                    final["usage"] = {
                        "prompt_tokens": prompt_tokens, "completion_tokens": n_out,
                        "total_tokens": prompt_tokens + n_out,
                    }
                send(final)
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
                state.count("200")
            except (BrokenPipeError, ConnectionResetError):
                state.count("client_disconnected")

    return H


def serve(args: argparse.Namespace) -> ThreadingHTTPServer:
    state = MockState(args)
    srv = ThreadingHTTPServer((args.host, args.port), make_handler(state))
    srv.daemon_threads = True
    srv.state = state  # type: ignore[attr-defined]
    return srv


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--base-ttft-ms", type=float, default=40)
    p.add_argument("--prefill-ms-per-token", type=float, default=0.02)
    p.add_argument("--itl-ms", type=float, default=8)
    p.add_argument("--queue-penalty", type=float, default=0.03, help="TTFT multiplier per other in-flight request")
    p.add_argument("--decode-penalty", type=float, default=0.04, help="ITL multiplier per other in-flight request")
    p.add_argument("--chars-per-token", type=float, default=4.0)
    p.add_argument("--fault-every", type=int, default=0, help="inject a fault on every Nth request")
    p.add_argument("--fault-kind", choices=["503", "429", "hang", "stream_error", "empty"], default="503")
    p.add_argument("--fault-once", action="store_true", help="inject the fault only on a request's first attempt")
    p.add_argument("--hang-s", type=float, default=5)
    p.add_argument("--require-pin", default=None, help="reject requests whose provider.only[0] differs")
    p.add_argument("--require-auth", action="store_true")
    p.add_argument("--keepalive", action="store_true", default=True)
    p.add_argument("--send-usage", action="store_true", default=True)
    p.add_argument("--no-usage", dest="send_usage", action="store_false")
    p.add_argument("--seed", type=int, default=1)
    return p


def main() -> None:
    args = build_parser().parse_args()
    srv = serve(args)
    print(f"mock listening on http://{args.host}:{srv.server_address[1]}", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
