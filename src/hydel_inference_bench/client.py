"""Streaming client for any OpenAI-compatible /v1/chat/completions endpoint (stdlib only).

Works against OpenRouter (with provider pinning), a self-hosted vLLM server, or the local mock.
Measures per request:
- ttft_s: send -> first streamed delta carrying content or reasoning text
- e2e_s: send -> stream end
- decode_tok_s: (completion_tokens - 1) / (e2e - ttft), using server usage when present
- itl_ms: mean inter-token latency over the decode phase (same denominator)
- chunk arrival times, for a chunk-based ITL cross-check
Retries 429/5xx/connection errors with backoff; every attempt is counted.
"""

from __future__ import annotations

import http.client
import json
import socket
import ssl
import time
import urllib.parse
from dataclasses import dataclass, field
from typing import Any

RETRY_STATUSES = {408, 429, 500, 502, 503, 504, 520, 524}


@dataclass
class RequestResult:
    ok: bool
    status: int | None = None
    error: str | None = None
    error_kind: str | None = None
    attempts: int = 1
    retries: int = 0
    ttft_s: float | None = None
    e2e_s: float | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    reasoning_tokens: int | None = None
    token_count_source: str | None = None
    decode_tok_s: float | None = None
    itl_ms: float | None = None
    content_chunks: int = 0
    chunk_itl_ms_p50: float | None = None
    finish_reason: str | None = None
    provider: str | None = None
    model: str | None = None
    started_mono: float = 0.0
    ended_mono: float = 0.0
    stream_errors: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        d = dict(self.__dict__)
        for k, v in list(d.items()):
            if isinstance(v, float):
                d[k] = round(v, 6)
        return d


class _Target:
    def __init__(self, base_url: str) -> None:
        u = urllib.parse.urlsplit(base_url)
        if u.scheme not in ("http", "https"):
            raise ValueError(f"unsupported base_url scheme: {u.scheme}")
        self.https = u.scheme == "https"
        self.host = u.hostname or "localhost"
        self.port = u.port or (443 if self.https else 80)
        path = u.path.rstrip("/")
        if not path.endswith("/v1"):
            path = path + "/v1"
        self.path = path + "/chat/completions"

    @property
    def is_local(self) -> bool:
        return self.host in ("localhost", "127.0.0.1", "::1", "0.0.0.0")


def _conn(t: _Target, timeout: float) -> http.client.HTTPConnection:
    if t.https:
        return http.client.HTTPSConnection(t.host, t.port, timeout=timeout, context=ssl.create_default_context())
    return http.client.HTTPConnection(t.host, t.port, timeout=timeout)


def _pct(vals: list[float], p: float) -> float | None:
    if not vals:
        return None
    o = sorted(vals)
    if len(o) == 1:
        return o[0]
    k = (len(o) - 1) * p / 100.0
    f = int(k)
    c = min(f + 1, len(o) - 1)
    return o[f] + (o[c] - o[f]) * (k - f)


def _delta_text(choice: dict[str, Any]) -> str:
    """Extract streamed text from a choice delta, including reasoning/thinking fields."""
    delta = choice.get("delta") or {}
    parts: list[str] = []
    for key in ("content", "reasoning", "reasoning_content", "thinking"):
        v = delta.get(key)
        if isinstance(v, str) and v:
            parts.append(v)
    msg = choice.get("message") or {}
    for key in ("content", "reasoning", "reasoning_content", "thinking"):
        v = msg.get(key)
        if isinstance(v, str) and v:
            parts.append(v)
    if not parts and choice.get("text"):
        parts.append(str(choice["text"]))
    return "".join(parts)


def _answer_tokens(completion_tokens: int | None, reasoning_tokens: int | None) -> int:
    """Tokens that count toward decode rate: completion minus reasoning/thinking."""
    n = int(completion_tokens or 0)
    r = int(reasoning_tokens or 0)
    return max(0, n - r)


def stream_once(t: _Target, headers: dict[str, str], body: dict[str, Any], timeout: float) -> RequestResult:
    res = RequestResult(ok=False)
    res.started_mono = time.monotonic()
    conn = _conn(t, timeout)
    chunk_times: list[float] = []
    first_t: float | None = None
    chars = 0
    usage: dict[str, Any] | None = None
    try:
        conn.request("POST", t.path, body=json.dumps(body).encode(), headers=headers)
        resp = conn.getresponse()
        res.status = resp.status
        if resp.status != 200:
            detail = resp.read(2000).decode(errors="replace")
            res.error = f"HTTP {resp.status}: {detail[:300]}"
            res.error_kind = "rate_limited" if resp.status == 429 else ("server_error" if resp.status >= 500 else "http_error")
            return res
        ctype = (resp.getheader("Content-Type") or "").lower()
        if "text/event-stream" not in ctype:
            # Some gateways return a JSON error with HTTP 200.
            raw = resp.read(4000).decode(errors="replace")
            res.error = f"non-stream response ({ctype}): {raw[:300]}"
            res.error_kind = "bad_response"
            try:
                j = json.loads(raw)
                if isinstance(j, dict) and j.get("error"):
                    code = (j["error"] or {}).get("code") if isinstance(j["error"], dict) else None
                    res.status = code if isinstance(code, int) else res.status
            except json.JSONDecodeError:
                pass
            return res
        done = False
        # SSE: join consecutive data: lines until a blank line. Also accept a single
        # data: line that is already valid JSON (common OpenAI/vLLM shape).
        data_buf: list[str] = []

        def _ingest(data: str, now: float) -> str | None:
            """Parse one SSE data payload. Returns 'done' | 'error' | None."""
            nonlocal usage, first_t, chars
            if data.strip() == "[DONE]":
                return "done"
            try:
                obj = json.loads(data)
            except json.JSONDecodeError:
                res.stream_errors.append(f"bad json chunk: {data[:80]}")
                return None
            if isinstance(obj, dict) and obj.get("error"):
                err = obj["error"]
                res.error = f"stream error: {json.dumps(err)[:300]}"
                res.error_kind = "stream_error"
                return "error"
            if obj.get("provider"):
                res.provider = obj["provider"]
            if obj.get("model"):
                res.model = obj["model"]
            if obj.get("usage"):
                usage = obj["usage"]
            for ch in obj.get("choices") or []:
                if ch.get("finish_reason"):
                    res.finish_reason = ch["finish_reason"]
                txt = _delta_text(ch)
                if txt:
                    if first_t is None:
                        first_t = now
                    chunk_times.append(now)
                    chars += len(txt)
            return None

        while True:
            line = resp.readline()
            if not line:
                break
            now = time.monotonic()
            if now - res.started_mono > timeout:
                raise TimeoutError("request exceeded timeout while streaming")
            s = line.decode("utf-8", errors="replace").strip("\r\n")
            if s.startswith(":"):
                continue  # SSE comment / OpenRouter keepalive
            if s.startswith("data:"):
                piece = s[5:].lstrip()
                data_buf.append(piece)
                # Fast path: complete JSON on one data: line (most providers).
                if len(data_buf) == 1:
                    try:
                        json.loads(piece)
                    except json.JSONDecodeError:
                        continue
                    outcome = _ingest(piece, now)
                    data_buf = []
                    if outcome == "done":
                        done = True
                        break
                    if outcome == "error":
                        return res
                continue
            if s == "":
                if not data_buf:
                    continue
                outcome = _ingest("\n".join(data_buf), now)
                data_buf = []
                if outcome == "done":
                    done = True
                    break
                if outcome == "error":
                    return res
                continue
            # Other SSE fields (event:, id:) — ignore; flush pending data first.
            if data_buf:
                outcome = _ingest("\n".join(data_buf), now)
                data_buf = []
                if outcome == "done":
                    done = True
                    break
                if outcome == "error":
                    return res
        if data_buf and not done:
            outcome = _ingest("\n".join(data_buf), time.monotonic())
            if outcome == "done":
                done = True
            if outcome == "error":
                return res
        end = time.monotonic()
        if usage:
            res.prompt_tokens = usage.get("prompt_tokens")
            res.completion_tokens = usage.get("completion_tokens")
            det = usage.get("completion_tokens_details") or {}
            if isinstance(det, dict):
                res.reasoning_tokens = det.get("reasoning_tokens")
            res.token_count_source = "usage"
        if first_t is None:
            # Usage-only terminal chunk (no content deltas) — still success if tokens present.
            if (res.completion_tokens or 0) > 0:
                first_t = res.started_mono
                res.ttft_s = 0.0
            else:
                res.error = "stream ended without any content" + ("" if done else " (no [DONE])")
                res.error_kind = "empty_stream"
                return res
        else:
            res.ttft_s = first_t - res.started_mono
        res.e2e_s = end - res.started_mono
        res.content_chunks = len(chunk_times)
        if res.completion_tokens is None:
            # Fallback: one token per content chunk if the server streams token-by-token, else chars/4.
            res.completion_tokens = len(chunk_times) if len(chunk_times) > 1 else max(1, int(chars / 4))
            res.token_count_source = "chunks_estimate"
        # Decode rate uses answer tokens only (exclude reasoning/thinking).
        n = _answer_tokens(res.completion_tokens, res.reasoning_tokens)
        decode_s = end - first_t
        if n > 1 and decode_s > 0:
            res.decode_tok_s = (n - 1) / decode_s
            res.itl_ms = decode_s / (n - 1) * 1000.0
        gaps = [(b - a) * 1000.0 for a, b in zip(chunk_times, chunk_times[1:])]
        res.chunk_itl_ms_p50 = _pct(gaps, 50)
        res.ok = True
        return res
    except (TimeoutError, socket.timeout) as exc:
        res.error = f"timeout: {exc}"
        res.error_kind = "timeout"
        return res
    except (ConnectionError, http.client.HTTPException, OSError) as exc:
        res.error = f"{type(exc).__name__}: {exc}"
        res.error_kind = "connection_error"
        return res
    finally:
        res.ended_mono = time.monotonic()
        conn.close()


def run_request(
    base_url: str,
    api_key: str | None,
    body: dict[str, Any],
    *,
    timeout: float = 120.0,
    max_retries: int = 2,
    backoff_s: float = 1.0,
    extra_headers: dict[str, str] | None = None,
) -> RequestResult:
    t = _Target(base_url)
    headers = {"Content-Type": "application/json", "Accept": "text/event-stream"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    if extra_headers:
        headers.update(extra_headers)
    attempt = 0
    total_retries = 0
    started = time.monotonic()
    while True:
        attempt += 1
        res = stream_once(t, headers, body, timeout)
        retryable = (not res.ok) and (
            res.error_kind in ("connection_error", "rate_limited", "server_error")
            or (res.status in RETRY_STATUSES)
        )
        if res.ok or not retryable or total_retries >= max_retries:
            res.attempts = attempt
            res.retries = total_retries
            # Latency (ttft/e2e) is measured on the final attempt only; retries are counted separately.
            return res
        total_retries += 1
        time.sleep(backoff_s * (2 ** (total_retries - 1)))
