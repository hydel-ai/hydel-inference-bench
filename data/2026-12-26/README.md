# Live benchmark results, December 26, 2026

These are the `results.json` files from the live runs Hydel did on December 26, 2026. Each file is the unmodified output of the harness for one target. Per-request logs and run logs are not included.

| Folder | Target | Models | Cells |
|---|---|---|---|
| `openrouter_tenstorrent` | OpenRouter, pinned to Tenstorrent | Qwen3 32B, Qwen3.8 27B | 28 |
| `openrouter_deepinfra` | OpenRouter, pinned to DeepInfra | Qwen3 32B, Qwen3.8 27B | 28 |
| `openrouter_coreweave` | OpenRouter, pinned to CoreWeave | Qwen3.8 27B | 16 |
| `openrouter_cerebras` | OpenRouter, pinned to Cerebras | Qwen3.8 27B | 16 |
| `openrouter_chutes` | OpenRouter, pinned to Chutes | Qwen3.8 27B | 16 |
| `vllm_rtxpro6000_qwen3.8_27b` | vLLM on 1x RTX PRO 6000 Blackwell | Qwen3.8 27B | 16 |
| `vllm_rtxpro6000_qwen3_32b` | vLLM on 1x RTX PRO 6000 Blackwell | Qwen3 32B | 12 |

All runs used concurrency 1, 4, 16 and 32, seed 1234, reasoning off, and the default request counts. Cerebras, CoreWeave and Chutes were run on Qwen3.8 27B only. Qwen3 32B has no `long_32k` cells on the self-hosted run.

Two notes on the files:

- The two vLLM runs have `"mock": true`. That field only means the client talked to a local address (`http://127.0.0.1:18000/v1`), which is where the vLLM server was running. The numbers are from the real GPU.
- The RTX PRO 6000 host had the board power limit set to 300 W, while the card's default is 600 W. The energy numbers reflect that limit.

## Reproducing a hosted run

```bash
export OPENROUTER_API_KEY=...

hydel-inference-bench run --target openrouter \
  --base-url https://openrouter.ai/api/v1 \
  --api-key-env OPENROUTER_API_KEY \
  --pin-provider tenstorrent \
  --live --label tenstorrent --out runs/tenstorrent
```

Repeat with `--pin-provider` and `--label` set to deepinfra, coreweave, cerebras or chutes. For CoreWeave, Cerebras and Chutes, also add `--models qwen/qwen3.8-27b` to match the original runs.

## Reproducing the self-hosted run

```bash
vllm serve Qwen/Qwen3.8-27B --port 8000

hydel-inference-bench run --target vllm --base-url http://127.0.0.1:8000/v1 \
  --telemetry --models qwen/qwen3.8-27b \
  --label vllm-rtxpro6000-qwen3.8-27b --out runs/vllm-27b
```

Results will not match exactly. Hosted providers change over time and carry other traffic, network latency depends on where the client runs, and GPU results depend on the host configuration. The shapes of the curves across concurrency levels should be comparable.

To put a new run next to a reference run:

```bash
hydel-inference-bench compare runs/coreweave/results.json data/2026-12-26/openrouter_coreweave/results.json \
  --name-a "CoreWeave, new run" --name-b "CoreWeave, Dec 26"
```
