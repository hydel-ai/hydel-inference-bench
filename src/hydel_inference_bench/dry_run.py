#!/usr/bin/env python3
"""End-to-end dry run (no spend) of the inference benchmark against the local mock server.

Scenarios:
  1. openrouter-pinned : full default matrix (Qwen3 32B x3 profiles, Qwen3.8 27B x4 profiles) x c=1,4,16,32,
                         target=openrouter with provider pin -> mock requires pin 'tenstorrent'.
  2. vllm-telemetry    : target=vllm with fake nvidia-smi telemetry -> energy + J/output token.
  3. faults-503        : every 5th request returns 503 -> retries recover.
  4. faults-hang       : every 6th request hangs -> client timeout recorded, no retry storm.
  5. faults-stream     : mid-stream error + empty stream recorded as failures.
  6. guards            : non-local URL without --live refused.
Checks JSON/Markdown outputs, metric sanity, concurrency actually reached, and that public outputs
carry no pricing fields. Writes dry_run_report.json.
"""

from __future__ import annotations

import json
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
from . import mock_server  # noqa: E402

OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path.cwd() / "hydel_inference_bench_dry_run"


def start_mock(port: int, **kw):
    argv = ["--port", str(port)]
    for k, v in kw.items():
        if isinstance(v, bool):
            if v:
                argv.append("--" + k.replace("_", "-"))
        else:
            argv += ["--" + k.replace("_", "-"), str(v)]
    args = mock_server.build_parser().parse_args(argv)
    srv = mock_server.serve(args)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    return srv


def stats(port: int) -> dict:
    return json.loads(urllib.request.urlopen(f"http://127.0.0.1:{port}/__stats", timeout=10).read())


def bench(port: int, out: Path, *extra: str) -> subprocess.CompletedProcess:
    cmd = [sys.executable, "-m", "hydel_inference_bench", "run", "--base-url", f"http://127.0.0.1:{port}/v1", "--out", str(out),
           "--prompt-scale", "0.25", "--output-scale", "0.0625", "--backoff", "0.2", *extra]
    return subprocess.run(cmd, capture_output=True, text=True, timeout=900)


def check_outputs(out: Path, checks: list, name: str, expect_energy: bool = False) -> dict:
    res = json.loads((out / "results.json").read_text())
    md = (out / "summary.md").read_text()
    rows = [json.loads(l) for l in (out / "requests.jsonl").read_text().splitlines()]
    checks.append((f"{name}: results.json has cells", len(res["cells"]) > 0))
    checks.append((f"{name}: requests.jsonl rows == planned requests", len(rows) == sum(c["requests"] for c in res["cells"])))
    checks.append((f"{name}: summary.md has table header", "TTFT p50 (ms)" in md and "Aggregate out tok/s" in md))
    blob = (json.dumps(res) + md + json.dumps(rows)).lower()
    checks.append((f"{name}: outputs contain no pricing fields",
                   not any(k in blob for k in ("cost", "price", "usd", "mtok"))))
    ok_cells = [c for c in res["cells"] if c["completed"]]
    sane = all(c["ttft_ms_p50"] and c["ttft_ms_p50"] > 0 and c["ttft_ms_p95"] >= c["ttft_ms_p50"]
               and c["decode_tok_s_p50"] and c["decode_tok_s_p50"] > 0 and c["itl_ms_p50"] and c["itl_ms_p50"] > 0
               and c["aggregate_output_tok_s"] and c["aggregate_output_tok_s"] > 0 for c in ok_cells)
    checks.append((f"{name}: TTFT/ITL/decode/aggregate metrics present and sane", sane and bool(ok_cells)))
    usage = all("usage" in c["token_count_sources"] for c in ok_cells)
    checks.append((f"{name}: token counts come from server usage", usage))
    if expect_energy:
        en = [c for c in res["cells"] if c.get("energy", {}).get("joules_per_output_token")]
        checks.append((f"{name}: energy + J/output token computed for every cell", len(en) == len(res["cells"])))
        checks.append((f"{name}: energy table in summary.md", "J / output token" in md))
    return res


def main(out: str | Path | None = None) -> int:
    global OUT
    if out is not None:
        OUT = Path(out)
    OUT.mkdir(parents=True, exist_ok=True)
    checks: list = []
    report: dict = {"started": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "scenarios": {}}

    # 1. OpenRouter-style pinned full matrix
    srv = start_mock(8811, require_pin="tenstorrent")
    t = time.time()
    p = bench(8811, OUT / "1_openrouter_pinned", "--target", "openrouter", "--pin-provider", "tenstorrent",
              "--label", "mock-tenstorrent-pinned")
    st = stats(8811)
    srv.shutdown()
    checks.append(("openrouter-pinned: exit 0", p.returncode == 0))
    if p.returncode != 0:
        print(p.stdout, p.stderr)
    res = check_outputs(OUT / "1_openrouter_pinned", checks, "openrouter-pinned")
    checks.append(("openrouter-pinned: 28 cells (3+4 profiles x 4 concurrencies)", len(res["cells"]) == 28))
    checks.append(("openrouter-pinned: mock saw pin tenstorrent on every request",
                   all(x == {"only": ["tenstorrent"], "allow_fallbacks": False} for x in st["providers_seen"]) and bool(st["providers_seen"])))
    checks.append(("openrouter-pinned: responses report provider Tenstorrent",
                   all(c["providers_seen"] == ["Tenstorrent"] for c in res["cells"])))
    checks.append(("openrouter-pinned: mock peak in-flight reached 32", st["peak_inflight"] >= 32))
    c1 = [c for c in res["cells"] if c["profile"] == "short_chat" and c["concurrency"] == 1 and c["model"] == "qwen/qwen3-32b"][0]
    c32 = [c for c in res["cells"] if c["profile"] == "short_chat" and c["concurrency"] == 32 and c["model"] == "qwen/qwen3-32b"][0]
    checks.append(("openrouter-pinned: aggregate throughput scales from c=1 to c=32",
                   c32["aggregate_output_tok_s"] > 3 * c1["aggregate_output_tok_s"]))
    checks.append(("openrouter-pinned: no internal/ directory written",
                   not (OUT / "1_openrouter_pinned" / "internal").exists()))
    report["scenarios"]["openrouter_pinned"] = {"seconds": round(time.time() - t, 1), "mock_stats": st,
                                              "cells": len(res["cells"]), "requests": sum(c["requests"] for c in res["cells"])}

    # 2. vLLM-style with telemetry
    srv = start_mock(8812)
    p = bench(8812, OUT / "2_vllm_telemetry", "--target", "vllm", "--ignore-eos", "--telemetry",
              "--nvidia-smi", str(HERE / "fake_nvidia_smi.py"), "--label", "mock-vllm-1gpu",
              "--models", "qwen/qwen3-32b=short_chat,rag_8k;qwen/qwen3.8-27b=long_32k")
    srv.shutdown()
    checks.append(("vllm-telemetry: exit 0", p.returncode == 0))
    if p.returncode != 0:
        print(p.stdout, p.stderr)
    res2 = check_outputs(OUT / "2_vllm_telemetry", checks, "vllm-telemetry", expect_energy=True)
    checks.append(("vllm-telemetry: no internal/ directory written",
                   not (OUT / "2_vllm_telemetry" / "internal").exists()))
    report["scenarios"]["vllm_telemetry"] = {"cells": len(res2["cells"])}

    small = ["--models", "qwen/qwen3-32b=short_chat,code_gen", "--concurrency", "1,4,16"]

    # 3. 503s -> retries
    srv = start_mock(8813, fault_every=5, fault_kind="503", fault_once=True)
    p = bench(8813, OUT / "3_faults_503", "--target", "mock", "--max-retries", "2", *small)
    st = stats(8813)
    srv.shutdown()
    res3 = check_outputs(OUT / "3_faults_503", checks, "faults-503")
    retries = sum(c["retries"] for c in res3["cells"])
    failed = sum(c["failed"] for c in res3["cells"])
    checks.append(("faults-503: retries happened", retries > 0))
    checks.append(("faults-503: retried requests recovered (0 failed)", failed == 0))
    report["scenarios"]["faults_503"] = {"retries": retries, "failed": failed, "mock_503": st["by_status"].get("503", 0)}

    # 3b. 503s with no retries -> failures counted
    srv = start_mock(8816, fault_every=5, fault_kind="503")
    p = bench(8816, OUT / "3b_faults_503_noretry", "--target", "mock", "--max-retries", "0", *small)
    srv.shutdown()
    res3b = json.loads((OUT / "3b_faults_503_noretry" / "results.json").read_text())
    failed = sum(c["failed"] for c in res3b["cells"])
    kinds = {}
    for c in res3b["cells"]:
        for k, v in c["errors_by_kind"].items():
            kinds[k] = kinds.get(k, 0) + v
    checks.append(("faults-503-noretry: server errors counted in error rate", failed > 0 and kinds.get("server_error", 0) == failed))
    report["scenarios"]["faults_503_noretry"] = {"failed": failed, "kinds": kinds}

    # 4. hangs -> timeouts
    srv = start_mock(8814, fault_every=6, fault_kind="hang", hang_s=4)
    t = time.time()
    p = bench(8814, OUT / "4_faults_hang", "--target", "mock", "--timeout", "1.5", "--max-retries", "1", *small)
    srv.shutdown()
    res4 = json.loads((OUT / "4_faults_hang" / "results.json").read_text())
    timeouts = sum(c["timeouts"] for c in res4["cells"])
    checks.append(("faults-hang: timeouts recorded", timeouts > 0))
    checks.append(("faults-hang: run finished despite hangs", p.returncode == 0 and time.time() - t < 300))
    report["scenarios"]["faults_hang"] = {"timeouts": timeouts, "seconds": round(time.time() - t, 1)}

    # 5. stream errors + empty streams
    kinds_all = {}
    for port, kind in ((8815, "stream_error"), (8817, "empty")):
        srv = start_mock(port, fault_every=4, fault_kind=kind)
        bench(port, OUT / f"5_faults_{kind}", "--target", "mock", "--max-retries", "2", *small)
        srv.shutdown()
        rr = json.loads((OUT / f"5_faults_{kind}" / "results.json").read_text())
        for c in rr["cells"]:
            for k, v in c["errors_by_kind"].items():
                kinds_all[k] = kinds_all.get(k, 0) + v
    checks.append(("faults-stream: mid-stream errors recorded", kinds_all.get("stream_error", 0) > 0))
    checks.append(("faults-stream: empty streams recorded", kinds_all.get("empty_stream", 0) > 0))
    report["scenarios"]["faults_stream"] = {"kinds": kinds_all}

    # 6. live guard (no network: refused before connecting)
    g1 = subprocess.run([sys.executable, "-m", "hydel_inference_bench", "run", "--target", "openrouter", "--base-url",
                         "https://openrouter.ai/api/v1", "--out", str(OUT / "6_guard")], capture_output=True, text=True)
    checks.append(("guards: non-local URL without --live refused", g1.returncode != 0 and "without --live" in (g1.stderr + g1.stdout)))

    report["checks"] = [{"check": c, "pass": bool(ok)} for c, ok in checks]
    report["passed"] = sum(1 for _, ok in checks if ok)
    report["total"] = len(checks)
    (OUT / "dry_run_report.json").write_text(json.dumps(report, indent=2))
    for c, ok in checks:
        print(("PASS " if ok else "FAIL ") + c)
    print(f"{report['passed']}/{report['total']} checks passed; report {OUT / 'dry_run_report.json'}")
    return 0 if report["passed"] == report["total"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
