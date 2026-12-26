"""Inference benchmark driver: workloads x concurrency against any OpenAI-compatible endpoint.

  hydel-inference-bench plan                 print the request matrix and token budget, send nothing
  hydel-inference-bench dry-run              full end-to-end run against the local mock server (no spend)
  hydel-inference-bench run --target ...     run the matrix against an endpoint

A non-local --base-url is refused unless --live is given, so a paid endpoint is never hit by accident.

Outputs per run directory:
  results.json        full structured results
  requests.jsonl      one line per request
  summary.md          Markdown tables (latency, throughput, errors, energy)
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import math
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from . import workloads as W  # noqa: E402
from .client import RequestResult, _Target, run_request  # noqa: E402
from .telemetry import TelemetrySampler, energy_for_window  # noqa: E402

OPENROUTER_BASE = "https://openrouter.ai/api/v1"


def pct(vals: list[Any], p: float) -> float | None:
    vals = [v for v in vals if v is not None]
    if not vals:
        return None
    o = sorted(vals)
    if len(o) == 1:
        return round(o[0], 4)
    k = (len(o) - 1) * p / 100.0
    f = int(k)
    c = min(f + 1, len(o) - 1)
    return round(o[f] + (o[c] - o[f]) * (k - f), 4)


def r(x: float | None, n: int = 3) -> float | None:
    return None if x is None else round(x, n)


def parse_models(spec: str | None) -> dict[str, list[str]]:
    if not spec:
        return {k: list(v) for k, v in W.DEFAULT_MATRIX.items()}
    out: dict[str, list[str]] = {}
    for part in spec.split(";"):
        if not part.strip():
            continue
        model, _, profs = part.partition("=")
        model = model.strip()
        plist = [p.strip() for p in profs.split(",") if p.strip()] or list(W.DEFAULT_MATRIX.get(model, W.PROFILES))
        for p in plist:
            if p not in W.PROFILES:
                raise SystemExit(f"unknown profile {p}")
        out[model] = plist
    return out


def requests_for(conc: int, per_level: int, mult: float) -> int:
    return max(per_level, int(math.ceil(conc * mult)))


def build_cells(args: argparse.Namespace) -> list[dict[str, Any]]:
    matrix = parse_models(args.models)
    concs = [int(c) for c in args.concurrency.split(",") if c.strip()]
    cells = []
    for model, profs in matrix.items():
        for prof in profs:
            for c in concs:
                cells.append({"model": model, "profile": prof, "concurrency": c,
                              "requests": requests_for(c, args.requests_per_level, args.requests_mult)})
    return cells


def make_body(args: argparse.Namespace, model: str, prof: W.Profile, messages: list[dict[str, str]]) -> dict[str, Any]:
    out_tokens = max(4, int(prof.output_tokens * args.output_scale))
    body: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "max_tokens": out_tokens,
        "temperature": 0.0,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if args.ignore_eos:
        # vLLM honours ignore_eos so every request decodes exactly max_tokens. Hosted APIs may not.
        body["ignore_eos"] = True
    if args.reasoning == "off":
        body["reasoning"] = {"enabled": False}
        if args.target == "vllm":
            body["chat_template_kwargs"] = {"enable_thinking": False}
    if args.target == "openrouter" and args.pin_provider:
        body["provider"] = {"only": [args.pin_provider], "allow_fallbacks": False}
        if args.quantizations:
            body["provider"]["quantizations"] = [q.strip() for q in args.quantizations.split(",")]
    if args.extra_body:
        body.update(json.loads(args.extra_body))
    return body


def summarize_cell(cell: dict[str, Any], results: list[RequestResult], wall_s: float,
                   energy: dict[str, Any] | None) -> dict[str, Any]:
    ok = [x for x in results if x.ok]
    errs: dict[str, int] = {}
    for x in results:
        if not x.ok:
            errs[x.error_kind or "unknown"] = errs.get(x.error_kind or "unknown", 0) + 1
    out_tokens = sum(x.completion_tokens or 0 for x in ok)
    in_tokens = sum(x.prompt_tokens or 0 for x in ok)
    dec = [x.decode_tok_s for x in ok if x.decode_tok_s]
    tt50, tt95 = pct([x.ttft_s for x in ok], 50), pct([x.ttft_s for x in ok], 95)
    s: dict[str, Any] = {
        **cell,
        "completed": len(ok),
        "failed": len(results) - len(ok),
        "error_rate": round((len(results) - len(ok)) / len(results), 4) if results else None,
        "errors_by_kind": errs,
        "timeouts": errs.get("timeout", 0),
        "retries": sum(x.retries for x in results),
        "wall_s": round(wall_s, 3),
        "prompt_tokens_total": in_tokens,
        "completion_tokens_total": out_tokens,
        "prompt_tokens_mean": r(in_tokens / len(ok), 1) if ok else None,
        "completion_tokens_mean": r(out_tokens / len(ok), 1) if ok else None,
        "token_count_sources": sorted({x.token_count_source for x in ok if x.token_count_source}),
        "ttft_ms_p50": r(tt50 * 1000, 1) if tt50 is not None else None,
        "ttft_ms_p95": r(tt95 * 1000, 1) if tt95 is not None else None,
        "e2e_s_p50": pct([x.e2e_s for x in ok], 50),
        "e2e_s_p95": pct([x.e2e_s for x in ok], 95),
        "decode_tok_s_p50": pct(dec, 50),
        "decode_tok_s_mean": r(sum(dec) / len(dec), 2) if dec else None,
        "itl_ms_p50": pct([x.itl_ms for x in ok], 50),
        "itl_ms_p95": pct([x.itl_ms for x in ok], 95),
        "chunk_itl_ms_p50": pct([x.chunk_itl_ms_p50 for x in ok], 50),
        "aggregate_output_tok_s": r(out_tokens / wall_s, 2) if wall_s > 0 else None,
        "request_throughput_rps": r(len(ok) / wall_s, 3) if wall_s > 0 else None,
        "finish_reasons": sorted({x.finish_reason for x in ok if x.finish_reason}),
        "providers_seen": sorted({x.provider for x in ok if x.provider}),
    }
    if energy:
        e = dict(energy)
        if e.get("energy_j") is not None and out_tokens:
            e["joules_per_output_token"] = round(e["energy_j"] / out_tokens, 4)
            if in_tokens:
                e["joules_per_total_token"] = round(e["energy_j"] / (in_tokens + out_tokens), 4)
        s["energy"] = e
    return s


def run_cell(args: argparse.Namespace, cell: dict[str, Any], api_key: str | None, sampler: TelemetrySampler | None,
             seed_base: int, log) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    prof = W.PROFILES[cell["profile"]]
    conc = cell["concurrency"]
    n = cell["requests"]
    bodies = [make_body(args, cell["model"], prof, W.build_prompt(prof, i, seed=seed_base, scale=args.prompt_scale))
              for i in range(n)]
    results: list[Any] = [None] * n
    mj0 = sampler.energy_counter_mj() if sampler else None
    t0 = time.monotonic()
    with cf.ThreadPoolExecutor(max_workers=conc) as ex:
        futs = {
            ex.submit(run_request, args.base_url, api_key, b, timeout=args.timeout, max_retries=args.max_retries,
                      backoff_s=args.backoff): i
            for i, b in enumerate(bodies)
        }
        for f in cf.as_completed(futs):
            results[futs[f]] = f.result()
    t1 = time.monotonic()
    mj1 = sampler.energy_counter_mj() if sampler else None
    energy = energy_for_window(sampler, t0, t1, mj0, mj1) if sampler else None
    rs = [x for x in results if x is not None]
    summ = summarize_cell(cell, rs, t1 - t0, energy)
    rows = []
    for i, x in enumerate(rs):
        d = x.to_dict()
        d.update({"model": cell["model"], "profile": cell["profile"], "concurrency": conc, "index": i})
        rows.append(d)
    log(f"  {cell['model']} {cell['profile']} c={conc}: ok {summ['completed']}/{n}, "
        f"ttft p50 {summ['ttft_ms_p50']} ms, decode p50 {summ['decode_tok_s_p50']} tok/s, "
        f"agg {summ['aggregate_output_tok_s']} tok/s, retries {summ['retries']}")
    return summ, rows


def fmt(x: Any) -> str:
    if x is None:
        return "–"
    if isinstance(x, float):
        return f"{x:.1f}" if abs(x) >= 10 else f"{x:.2f}"
    return str(x)


def markdown_summary(doc: dict[str, Any]) -> str:
    pin = doc.get("pin_provider")
    lines = [
        f"# Inference efficiency benchmark — {doc['label']}",
        "",
        f"- Target: `{doc['target']}` at `{doc['base_url']}`" + (f", provider pinned to `{pin}` (no fallbacks)" if pin else ""),
        f"- Run: {doc['started_utc']} UTC" + (" — **dry run against local mock server; numbers are synthetic**" if doc.get("mock") else ""),
        f"- Concurrency: closed loop, {', '.join(str(c) for c in doc['concurrency'])} in flight",
        "- TTFT = request sent to first streamed token. Decode tok/s = per-request speed after the first token. "
        "Aggregate output tok/s = all output tokens in the cell / cell wall time.",
        "",
        "| Model | Workload | Conc. | OK/Total | TTFT p50 (ms) | TTFT p95 (ms) | Decode tok/s p50 | ITL p50 (ms) | ITL p95 (ms) | Aggregate out tok/s | Error rate | Timeouts | Retries |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for c in doc["cells"]:
        lines.append(
            f"| {c['model']} | {c['profile']} | {c['concurrency']} | {c['completed']}/{c['requests']} | "
            f"{fmt(c['ttft_ms_p50'])} | {fmt(c['ttft_ms_p95'])} | {fmt(c['decode_tok_s_p50'])} | {fmt(c['itl_ms_p50'])} | "
            f"{fmt(c['itl_ms_p95'])} | {fmt(c['aggregate_output_tok_s'])} | {fmt((c['error_rate'] or 0) * 100)}% | "
            f"{c['timeouts']} | {c['retries']} |"
        )
    energy_cells = [c for c in doc["cells"] if c.get("energy") and c["energy"].get("energy_j") is not None]
    if energy_cells:
        lines += ["", "## GPU energy (self-hosted GPU only)", "",
                  "GPU board energy only; hosted APIs do not expose power, so this is not comparable to OpenRouter.", "",
                  "| Model | Workload | Conc. | Energy (J) | Source | Mean power (W) | Mean SM clock (MHz) | J / output token |",
                  "|---|---|---:|---:|---|---:|---:|---:|"]
        for c in energy_cells:
            e = c["energy"]
            lines.append(f"| {c['model']} | {c['profile']} | {c['concurrency']} | {fmt(e.get('energy_j'))} | {e.get('energy_source', '–')} | "
                         f"{fmt(e.get('mean_power_w'))} | {fmt(e.get('mean_sm_clock_mhz'))} | {fmt(e.get('joules_per_output_token'))} |")
    provs = sorted({p for c in doc["cells"] for p in c.get("providers_seen", [])})
    if provs:
        lines += ["", f"Providers reported in responses: {', '.join(provs)}"]
    if pin and provs and any(pin.lower() not in p.lower() for p in provs):
        lines += ["", f"**Error:** a response named a provider other than `{pin}` (fallback leak)."]
    lines += ["", "## Workloads", ""]
    for name in doc["profiles_used"]:
        lines.append(f"- `{name}`: {W.PROFILES[name].description}")
    return "\n".join(lines) + "\n"


# Field names that must never appear in results or summaries.
PUBLIC_FORBIDDEN = (
    "per_mtok",
    "usd_per_mtok",
    "usd_per_m_",
    "api_cost_usd",
    "gpu_cost_usd",
    "price_usd",
    "cost_usd",
    '"cost"',
    "'cost'",
)


def assert_public_clean(text: str, where: str) -> None:
    low = text.lower()
    hits = [k for k in PUBLIC_FORBIDDEN if k in low]
    if hits:
        raise RuntimeError(f"public output {where} contains pricing fields: {hits}")


def cmd_run(args: argparse.Namespace) -> int:
    target = _Target(args.base_url)
    if not target.is_local and not args.live:
        raise SystemExit("refusing non-local base_url without --live (paid). Use the mock server for dry runs.")
    cells = build_cells(args)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    logf = open(out / "run.log", "w")

    def log(msg: str) -> None:
        print(msg, flush=True)
        logf.write(msg + "\n")
        logf.flush()

    api_key = os.environ.get(args.api_key_env) if args.api_key_env else None
    if args.api_key_env and not api_key and not target.is_local:
        raise SystemExit(f"{args.api_key_env} is not set")

    sampler = None
    if args.telemetry:
        sampler = TelemetrySampler(args.nvidia_smi, args.telemetry_interval_ms)
        if not sampler.start():
            log(f"telemetry unavailable: {sampler.error}")
            sampler = None
        else:
            time.sleep(0.5)

    started = datetime.now(timezone.utc)
    log(f"run {args.label}: {len(cells)} cells, target {args.target} {args.base_url}")
    summaries: list[dict[str, Any]] = []
    all_rows: list[dict[str, Any]] = []
    try:
        if args.warmup:
            first = cells[0]
            prof = W.PROFILES[first["profile"]]
            wb = make_body(args, first["model"], prof, W.build_prompt(prof, 9999, seed=args.seed, scale=args.prompt_scale))
            wr = run_request(args.base_url, api_key, wb, timeout=args.timeout, max_retries=args.max_retries)
            log(f"  warmup ok={wr.ok} ttft={wr.ttft_s}")
        for idx, cell in enumerate(cells):
            s, rows = run_cell(args, cell, api_key, sampler, args.seed + idx * 1000, log)
            summaries.append(s)
            all_rows.extend(rows)
            # Hard-fail provider pin leaks (do not silently publish a fallback provider).
            if args.pin_provider:
                for p in s.get("providers_seen") or []:
                    if args.pin_provider.lower() not in str(p).lower():
                        raise SystemExit(
                            f"provider pin leak: expected {args.pin_provider!r}, saw {p!r}"
                        )
    finally:
        if sampler:
            sampler.stop()
    logf.close()

    doc = {
        "schema": "hydel.inference_bench.v1",
        "label": args.label,
        "target": args.target,
        "base_url": args.base_url,
        "pin_provider": args.pin_provider if args.target == "openrouter" else None,
        "mock": target.is_local,
        "live": bool(args.live),
        "started_utc": started.strftime("%Y-%m-%d %H:%M:%S"),
        "finished_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
        "concurrency": [int(c) for c in args.concurrency.split(",") if c.strip()],
        "profiles_used": sorted({c["profile"] for c in cells}),
        "settings": {
            "requests_per_level": args.requests_per_level, "requests_mult": args.requests_mult,
            "prompt_scale": args.prompt_scale, "output_scale": args.output_scale, "timeout_s": args.timeout,
            "max_retries": args.max_retries, "reasoning": args.reasoning, "ignore_eos": args.ignore_eos,
            "seed": args.seed, "telemetry": bool(sampler),
        },
        "cells": summaries,
    }
    pub = json.dumps(doc, indent=2)
    md = markdown_summary(doc)
    assert_public_clean(pub, "results.json")
    assert_public_clean(md, "summary.md")
    (out / "results.json").write_text(pub)
    (out / "summary.md").write_text(md)
    for row in all_rows:
        row.pop("cost", None)
    with open(out / "requests.jsonl", "w") as f:
        for row in all_rows:
            f.write(json.dumps(row) + "\n")
    print(f"wrote {out}/results.json, summary.md, requests.jsonl")
    return 0


def cmd_plan(args: argparse.Namespace) -> int:
    cells = build_cells(args)
    plan = {
        "cells": cells,
        "total_requests": sum(c["requests"] for c in cells),
        "target_input_tokens": int(sum(c["requests"] * W.PROFILES[c["profile"]].input_tokens * args.prompt_scale for c in cells)),
        "target_output_tokens": int(sum(c["requests"] * W.PROFILES[c["profile"]].output_tokens * args.output_scale for c in cells)),
    }
    print(json.dumps(plan, indent=2))
    return 0


def add_common(p: argparse.ArgumentParser) -> None:
    p.add_argument("--models", default=None, help="e.g. 'qwen/qwen3-32b=short_chat,code_gen;qwen/qwen3.8-27b'")
    p.add_argument("--concurrency", default="1,4,16,32")
    p.add_argument("--requests-per-level", type=int, default=8)
    p.add_argument("--requests-mult", type=float, default=2.0, help="requests per cell = max(per-level, mult*concurrency)")
    p.add_argument("--prompt-scale", type=float, default=1.0)
    p.add_argument("--output-scale", type=float, default=1.0)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    pp = sub.add_parser("plan")
    add_common(pp)
    pr = sub.add_parser("run")
    add_common(pr)
    pr.add_argument("--target", choices=["openrouter", "vllm", "mock"], default="mock")
    pr.add_argument("--base-url", default="http://127.0.0.1:8765/v1")
    pr.add_argument("--api-key-env", default=None)
    pr.add_argument("--pin-provider", default=None)
    pr.add_argument("--quantizations", default=None)
    pr.add_argument("--label", default="run")
    pr.add_argument("--out", required=True)
    pr.add_argument("--timeout", type=float, default=180.0)
    pr.add_argument("--max-retries", type=int, default=2)
    pr.add_argument("--backoff", type=float, default=1.0)
    pr.add_argument("--reasoning", choices=["off", "default"], default="off")
    pr.add_argument("--ignore-eos", action="store_true")
    pr.add_argument("--warmup", type=int, default=1)
    pr.add_argument("--seed", type=int, default=1234)
    pr.add_argument("--extra-body", default=None)
    pr.add_argument("--live", action="store_true")
    pr.add_argument("--telemetry", action="store_true")
    pr.add_argument("--nvidia-smi", default="nvidia-smi")
    pr.add_argument("--telemetry-interval-ms", type=int, default=200)
    args = ap.parse_args(argv)
    if args.cmd == "plan":
        return cmd_plan(args)
    return cmd_run(args)


if __name__ == "__main__":
    raise SystemExit(main())
