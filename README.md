# hydel-inference-bench

hydel-inference-bench is the benchmark harness Hydel used to measure LLM inference serving. It sends the same deterministic workloads, from the same client, to any endpoint that speaks the OpenAI streaming chat completions API. That includes OpenRouter, a self-hosted vLLM server, or any other compatible gateway. It is written in plain Python and has no runtime dependencies.

Most inference benchmarks send one prompt to an idle server. That tells you how fast a single stream is, but it says little about how a deployment behaves when real traffic arrives. hydel-inference-bench instead runs a matrix of workloads at several concurrency levels and records what happened to every request.

## What it measures

For each combination of model, workload and concurrency, the harness reports:

- **Time to first token (TTFT)**, p50 and p95. This is the time from sending the request until the first streamed token arrives. It covers network latency, queueing and prefill.
- **Decode speed**, the per-request tokens per second after the first token, plus inter-token latency (ITL). This is how fast the answer streams once it starts.
- **Aggregate output throughput**, meaning all output tokens produced in the cell divided by the cell's wall time. This is the number that shows how a server scales when many requests run in parallel.
- **Error rate by kind**, split into timeouts, server errors, rate limits, mid-stream errors and empty streams. Retries are counted separately, and latency is measured on the final attempt only.
- **GPU energy**, for a self-hosted NVIDIA GPU only. The harness samples nvidia-smi (and the NVML energy counter when it is available) and reports joules per output token for the GPU board.

## Workloads

| Workload | Shape | What it stresses |
|---|---|---|
| `short_chat` | about 256 input / 128 output tokens | mostly decode speed |
| `code_gen` | about 1K input / 512 output tokens | decode under a longer generation |
| `rag_8k` | about 8K input / 256 output tokens | prefill and KV cache |
| `long_32k` | about 32K input / 256 output tokens | prefill and KV cache at long context |

The default matrix runs `qwen/qwen3-32b` on the first three workloads and `qwen/qwen3.8-27b` on all four, each at concurrency 1, 4, 16 and 32. Each cell sends max(8, 2 x concurrency) requests in a closed loop. Prompts are deterministic for a given seed, so every target sees the same inputs, and each prompt carries a unique nonce so prefix caching cannot flatter a later request. Reasoning is turned off by default so the outputs are answer tokens. You can change the models, workloads and concurrency from the command line.

## Install

```bash
pip install hydel-inference-bench
```

Python 3.10 or newer is required.

The source code is on GitHub at https://github.com/hydel-ai/hydel-inference-bench.

## Try it without spending anything

```bash
hydel-inference-bench plan                 # prints the matrix and token budget, sends nothing
hydel-inference-bench --dry-run            # runs every scenario against a local mock server
```

The dry run starts a local mock of an OpenAI-compatible streaming server and exercises the full matrix, provider pinning, GPU telemetry (with a fake nvidia-smi), retries, timeouts and stream errors. It checks the outputs and writes a report to `./hydel_inference_bench_dry_run`. It never touches the network.

## Run against OpenRouter

Set your key in an environment variable. The harness reads the key from the variable you name and never writes it to disk.

```bash
export OPENROUTER_API_KEY=...

hydel-inference-bench run --target openrouter \
  --base-url https://openrouter.ai/api/v1 \
  --api-key-env OPENROUTER_API_KEY \
  --pin-provider coreweave \
  --live --label coreweave --out runs/coreweave
```

`--pin-provider` sends `provider: {only: [...], allow_fallbacks: false}`, so the request stays on one provider. The provider named in each response is recorded, and the run stops if a response names a different provider. Drop `--pin-provider` to let OpenRouter route normally.

## Run against a self-hosted vLLM server

```bash
vllm serve Qwen/Qwen3.8-27B --port 8000

hydel-inference-bench run --target vllm \
  --base-url http://127.0.0.1:8000/v1 \
  --ignore-eos --telemetry \
  --label vllm-1gpu --out runs/vllm
```

Any other OpenAI-compatible server works the same way. Point `--base-url` at it and pass `--api-key-env` if it needs a key.

A non-local `--base-url` is refused unless you pass `--live`. That way a paid endpoint is never hit by accident. `--live` is the only confirmation needed, so check `hydel-inference-bench plan` first if you want to know how many requests and tokens a run will send.

## Outputs

Each run writes three files to `--out`:

- `results.json`: one entry per cell with all metrics, the settings used and the providers seen.
- `requests.jsonl`: one line per request, with timings, token counts, status and error kind.
- `summary.md`: Markdown tables of latency, throughput, errors and energy.

To compare two runs side by side:

```bash
hydel-inference-bench compare runs/coreweave/results.json runs/vllm/results.json \
  --name-a "CoreWeave (OpenRouter)" --name-b "vLLM 1x GPU" --out compare.md
```

## Reference results from December 26, 2026

The source distribution includes the results of the live runs Hydel did on December 26, 2026, under [`data/2026-12-26/`](data/2026-12-26/). They cover five providers on OpenRouter (Tenstorrent, DeepInfra, CoreWeave, Cerebras and Chutes) and a self-hosted RTX PRO 6000 Blackwell running vLLM. See the README in that folder for what each file contains and how to reproduce the runs.

## Things to keep in mind when comparing results

- TTFT for a hosted API includes internet and gateway latency from wherever the client runs. Run the client from the same machine for every target, and say where that was.
- A shared hosted endpoint also carries other customers' traffic, and you cannot see that load.
- Hosted APIs may ignore `ignore_eos`. Compare completion token counts, which are reported per cell, before comparing throughput.
- Precision matters. If one target serves fp8 and another serves fp16, say so.
- Energy can only be measured on hardware you control.

## License

MIT. See [LICENSE](LICENSE).
