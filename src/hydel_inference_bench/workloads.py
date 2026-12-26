"""Workload profiles and the default run matrix for the inference-efficiency benchmark.

Profiles are synthetic but shaped like real traffic (chat, code, RAG / long context). Prompts are
deterministic per (profile, index, seed) so every target sees byte-identical inputs. Each prompt
carries a unique nonce so provider-side prefix caching cannot make a later request look faster.

Token counts are targets. The harness records the server-reported prompt_tokens (usage) and the
report uses those, not the targets.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field

# Rough English chars-per-token for filler text. Only used to size prompts; usage is authoritative.
CHARS_PER_TOKEN = 4.0


@dataclass(frozen=True)
class Profile:
    name: str
    input_tokens: int
    output_tokens: int
    kind: str  # chat | code | rag
    description: str


PROFILES: dict[str, Profile] = {
    "short_chat": Profile("short_chat", 256, 128, "chat", "Short multi-turn chat question (~256 in / 128 out)"),
    "code_gen": Profile("code_gen", 1024, 512, "code", "Code generation from a spec with surrounding code (~1K in / 512 out)"),
    "rag_8k": Profile("rag_8k", 8192, 256, "rag", "RAG: retrieved passages + question (~8K in / 256 out)"),
    "long_32k": Profile("long_32k", 32768, 256, "rag", "Long-context document QA (~32K in / 256 out)"),
}

# Tenstorrent serves Qwen3 32B with a 20,000-token context on OpenRouter, so long_32k is 27B-only.
DEFAULT_MATRIX: dict[str, list[str]] = {
    "qwen/qwen3-32b": ["short_chat", "code_gen", "rag_8k"],
    "qwen/qwen3.8-27b": ["short_chat", "code_gen", "rag_8k", "long_32k"],
}
DEFAULT_CONCURRENCY = [1, 4, 16, 32]

# Hugging Face repos for the self-hosted vLLM side.
HF_MODELS = {
    "qwen/qwen3-32b": "Qwen/Qwen3-32B",
    "qwen/qwen3.8-27b": "Qwen/Qwen3.8-27B",
}

_WORDS = (
    "system node memory latency throughput request batch cache kernel tensor model token sequence "
    "scheduler queue cluster network storage driver firmware power thermal clock bandwidth route "
    "service client server index vector query document report window sample metric budget region"
).split()

_CODE = '''
def handle_{n}(request, cache):
    key = request.get("key")
    if key in cache:
        return cache[key]
    result = compute_{n}(request["payload"], retries=3)
    cache[key] = result
    return result
'''

_PASSAGE = (
    "Passage {n}: The operations team recorded that node {n} sustained a steady load during the "
    "measurement window. Throughput varied with batch size, and the scheduler moved queued requests "
    "when memory pressure rose. Maintenance ticket {n} notes a firmware update applied earlier. "
)


def _filler_words(rng: random.Random, n_tokens: int) -> str:
    # ~1.3 tokens per common word for these models; good enough for sizing.
    n_words = max(1, int(n_tokens / 1.05))  # calibrated: ~1.05 tok/word on this filler
    return " ".join(rng.choice(_WORDS) for _ in range(n_words))


def build_prompt(profile: Profile, index: int, seed: int = 0, scale: float = 1.0) -> list[dict[str, str]]:
    """Chat messages for one request. `scale` shrinks prompts for fast dry runs."""
    rng = random.Random(f"{profile.name}:{index}:{seed}")
    nonce = f"[req {seed}-{profile.name}-{index}-{rng.randrange(10**9)}]"
    target = max(16, int(profile.input_tokens * scale))
    if profile.kind == "chat":
        body = _filler_words(rng, target - 40)
        user = (
            f"{nonce} Here is some background: {body}\n\n"
            "Question: Summarize the main operational concerns above and give two concrete recommendations."
        )
        return [
            {"role": "system", "content": "You are a helpful assistant. Answer directly."},
            {"role": "user", "content": user},
        ]
    if profile.kind == "code":
        parts, n = [], 0
        while sum(len(p) for p in parts) < (target - 80) * CHARS_PER_TOKEN:
            parts.append(_CODE.format(n=n))
            n += 1
        user = (
            f"{nonce} Given this module:\n```python\n{''.join(parts)}\n```\n"
            "Write a Python function that batches these handlers with a timeout and retries, with tests."
        )
        return [
            {"role": "system", "content": "You are an expert Python engineer."},
            {"role": "user", "content": user},
        ]
    # rag / long context
    parts, n = [], 0
    while sum(len(p) for p in parts) < (target - 60) * CHARS_PER_TOKEN:
        parts.append(_PASSAGE.format(n=n))
        n += 1
    user = (
        f"{nonce} Use only the passages below.\n\n{''.join(parts)}\n"
        "Question: Which maintenance ticket mentions a firmware update, and what did the scheduler do "
        "when memory pressure rose? Answer in a short paragraph."
    )
    return [
        {"role": "system", "content": "Answer questions using the provided passages."},
        {"role": "user", "content": user},
    ]
