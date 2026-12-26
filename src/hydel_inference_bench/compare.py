#!/usr/bin/env python3
"""Side-by-side Markdown comparison of two benchmark results (e.g. Tenstorrent-pinned OpenRouter vs vLLM on 1 GPU).

Reports latency, throughput, errors and GPU energy only.

  python3 inference_bench/compare.py A/results.json B/results.json --name-a "Tenstorrent (OpenRouter)" --name-b "vLLM 1x RTX PRO 6000" > compare.md
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def fmt(x):
    if x is None:
        return "–"
    if isinstance(x, float):
        return f"{x:.1f}" if abs(x) >= 10 else f"{x:.2f}"
    return str(x)


def ratio(a, b):
    if a is None or b in (None, 0):
        return "–"
    return f"{a / b:.2f}x"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--name-a", default="A")
    ap.add_argument("--name-b", default="B")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    A, B = json.loads(Path(args.a).read_text()), json.loads(Path(args.b).read_text())
    ia = {(c["model"], c["profile"], c["concurrency"]): c for c in A["cells"]}
    ib = {(c["model"], c["profile"], c["concurrency"]): c for c in B["cells"]}
    na, nb = args.name_a, args.name_b
    lines = [f"# Inference efficiency: {na} vs {nb}", ""]
    if A.get("mock") or B.get("mock"):
        lines += ["**Includes dry-run data from the local mock server; numbers are synthetic.**", ""]
    lines += [f"| Model | Workload | Conc. | TTFT p50 ms {na} | TTFT p50 ms {nb} | TTFT p95 ms {na} | TTFT p95 ms {nb} | "
              f"Decode tok/s {na} | Decode tok/s {nb} | Aggregate out tok/s {na} | Aggregate out tok/s {nb} | Agg. ratio {na}/{nb} | Error % {na} | Error % {nb} |",
              "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for k in sorted(set(ia) | set(ib), key=lambda k: (k[0], k[1], k[2])):
        a, b = ia.get(k, {}), ib.get(k, {})
        lines.append(
            f"| {k[0]} | {k[1]} | {k[2]} | {fmt(a.get('ttft_ms_p50'))} | {fmt(b.get('ttft_ms_p50'))} | "
            f"{fmt(a.get('ttft_ms_p95'))} | {fmt(b.get('ttft_ms_p95'))} | {fmt(a.get('decode_tok_s_p50'))} | {fmt(b.get('decode_tok_s_p50'))} | "
            f"{fmt(a.get('aggregate_output_tok_s'))} | {fmt(b.get('aggregate_output_tok_s'))} | "
            f"{ratio(a.get('aggregate_output_tok_s'), b.get('aggregate_output_tok_s'))} | "
            f"{fmt((a.get('error_rate') or 0) * 100) if a else '–'} | {fmt((b.get('error_rate') or 0) * 100) if b else '–'} |")
    eb = [c for c in B["cells"] if c.get("energy", {}).get("joules_per_output_token") is not None]
    ea = [c for c in A["cells"] if c.get("energy", {}).get("joules_per_output_token") is not None]
    for name, cells in ((na, ea), (nb, eb)):
        if cells:
            lines += ["", f"## GPU energy — {name} (GPU board only)", "",
                      "| Model | Workload | Conc. | Mean power (W) | J / output token |", "|---|---|---:|---:|---:|"]
            for c in cells:
                lines.append(f"| {c['model']} | {c['profile']} | {c['concurrency']} | {fmt(c['energy'].get('mean_power_w'))} | {fmt(c['energy'].get('joules_per_output_token'))} |")
    text = "\n".join(lines) + "\n"
    low = text.lower()
    assert not any(s in low for s in ("cost", "price", "usd", "mtok")), "comparison contains pricing fields"
    if args.out:
        Path(args.out).write_text(text)
    else:
        print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
