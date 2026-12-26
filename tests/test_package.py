"""Tests for the standalone hydel-inference-bench package. Everything runs locally against the mock server."""

from __future__ import annotations

import json
import subprocess
import sys
import threading
from pathlib import Path

import pytest

from hydel_inference_bench import __version__, mock_server
from hydel_inference_bench import workloads as W
from hydel_inference_bench.cli import main as cli_main

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "2026-12-26"
PRICING_WORDS = ("cost", "price", "usd", "mtok")
SMALL = ["--prompt-scale", "0.25", "--output-scale", "0.0625", "--backoff", "0.1"]


def run_cli(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, "-m", "hydel_inference_bench", *args], capture_output=True, text=True, timeout=900)


@pytest.fixture
def mock():
    servers = []

    def start(port: int, **kw):
        argv = ["--port", str(port)]
        for k, v in kw.items():
            if isinstance(v, bool):
                if v:
                    argv.append("--" + k.replace("_", "-"))
            else:
                argv += ["--" + k.replace("_", "-"), str(v)]
        srv = mock_server.serve(mock_server.build_parser().parse_args(argv))
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        servers.append(srv)
        return srv

    yield start
    for s in servers:
        s.shutdown()
        s.server_close()


def test_version():
    p = run_cli("--version")
    assert p.returncode == 0
    assert __version__ in p.stdout


def test_help():
    p = run_cli("--help")
    assert p.returncode == 0
    assert "dry-run" in p.stdout and "compare" in p.stdout


def test_plan_has_default_matrix_and_no_pricing():
    p = run_cli("plan")
    assert p.returncode == 0, p.stderr
    plan = json.loads(p.stdout)
    assert len(plan["cells"]) == 28
    assert plan["total_requests"] == sum(c["requests"] for c in plan["cells"])
    assert not any(w in p.stdout.lower() for w in PRICING_WORDS)


def test_prompts_are_deterministic_and_unique():
    prof = W.PROFILES["short_chat"]
    assert W.build_prompt(prof, 0, seed=1) == W.build_prompt(prof, 0, seed=1)
    assert W.build_prompt(prof, 0, seed=1) != W.build_prompt(prof, 1, seed=1)


def test_non_local_without_live_is_refused(tmp_path):
    p = run_cli("run", "--target", "openrouter", "--base-url", "https://openrouter.ai/api/v1", "--out", str(tmp_path / "g"))
    assert p.returncode != 0
    assert "without --live" in (p.stderr + p.stdout)
    assert not (tmp_path / "g").exists()


@pytest.mark.parametrize("flag", ["--internal-cost", "--gpu-usd-per-hr", "--max-usd"])
def test_removed_pricing_flags_are_rejected(tmp_path, flag):
    p = run_cli("run", "--out", str(tmp_path / "x"), flag, "1")
    assert p.returncode != 0
    assert "unrecognized arguments" in p.stderr


def test_run_against_mock_pinned(mock, tmp_path):
    mock(28931, require_pin="tenstorrent")
    out = tmp_path / "pinned"
    p = run_cli("run", "--base-url", "http://127.0.0.1:28931/v1", "--out", str(out),
                "--target", "openrouter", "--pin-provider", "tenstorrent",
                "--models", "qwen/qwen3-32b=short_chat,code_gen", "--concurrency", "1,4", *SMALL)
    assert p.returncode == 0, p.stdout + p.stderr
    res = json.loads((out / "results.json").read_text())
    assert len(res["cells"]) == 4
    assert all(c["completed"] == c["requests"] for c in res["cells"])
    assert all(c["providers_seen"] == ["Tenstorrent"] for c in res["cells"])
    assert all(c["ttft_ms_p50"] > 0 and c["decode_tok_s_p50"] > 0 for c in res["cells"])
    rows = (out / "requests.jsonl").read_text().splitlines()
    assert len(rows) == sum(c["requests"] for c in res["cells"])
    assert not (out / "internal").exists()
    blob = "".join((out / f).read_text() for f in ("results.json", "requests.jsonl", "summary.md")).lower()
    assert not any(w in blob for w in PRICING_WORDS)


def test_pin_mismatch_is_reported_as_error(mock, tmp_path):
    # The mock rejects a pin it does not serve, the way a pinned provider that cannot serve the model would.
    mock(28932, require_pin="tenstorrent")
    out = tmp_path / "mismatch"
    p = run_cli("run", "--base-url", "http://127.0.0.1:28932/v1", "--out", str(out),
                "--target", "openrouter", "--pin-provider", "someone-else",
                "--models", "qwen/qwen3-32b=short_chat", "--concurrency", "1", "--max-retries", "0", *SMALL)
    assert p.returncode == 0, p.stdout + p.stderr
    res = json.loads((out / "results.json").read_text())
    assert res["cells"][0]["completed"] == 0
    assert res["cells"][0]["errors_by_kind"].get("http_error", 0) == res["cells"][0]["requests"]


def test_server_errors_without_retries_are_counted(mock, tmp_path):
    mock(28933, fault_every=3, fault_kind="503")
    out = tmp_path / "503"
    p = run_cli("run", "--base-url", "http://127.0.0.1:28933/v1", "--out", str(out),
                "--models", "qwen/qwen3-32b=short_chat", "--concurrency", "1,4", "--max-retries", "0", *SMALL)
    assert p.returncode == 0, p.stdout + p.stderr
    res = json.loads((out / "results.json").read_text())
    failed = sum(c["failed"] for c in res["cells"])
    assert failed > 0
    assert sum(c["errors_by_kind"].get("server_error", 0) for c in res["cells"]) == failed


def test_energy_with_fake_telemetry(mock, tmp_path):
    import hydel_inference_bench

    mock(28934)
    fake = Path(hydel_inference_bench.__file__).resolve().parent / "fake_nvidia_smi.py"
    out = tmp_path / "energy"
    p = run_cli("run", "--base-url", "http://127.0.0.1:28934/v1", "--out", str(out), "--target", "vllm",
                "--telemetry", "--nvidia-smi", str(fake),
                "--models", "qwen/qwen3-32b=short_chat", "--concurrency", "1,4", *SMALL)
    assert p.returncode == 0, p.stdout + p.stderr
    res = json.loads((out / "results.json").read_text())
    assert all(c.get("energy", {}).get("joules_per_output_token") for c in res["cells"])
    assert "J / output token" in (out / "summary.md").read_text()


def test_dry_run_flag_passes(tmp_path):
    out = tmp_path / "dry"
    p = run_cli("--dry-run", "--out", str(out))
    assert p.returncode == 0, p.stdout + p.stderr
    report = json.loads((out / "dry_run_report.json").read_text())
    assert report["passed"] == report["total"]
    assert report["total"] >= 25


def test_compare_reference_results():
    a = DATA / "openrouter_coreweave" / "results.json"
    b = DATA / "vllm_rtxpro6000_qwen3.8_27b" / "results.json"
    if not a.exists():
        pytest.skip("reference data ships in the sdist only")
    p = run_cli("compare", str(a), str(b), "--name-a", "CoreWeave", "--name-b", "vLLM")
    assert p.returncode == 0, p.stderr
    assert "TTFT p50" in p.stdout and "J / output token" in p.stdout


def test_reference_results_present_and_clean():
    if not DATA.exists():
        pytest.skip("reference data ships in the sdist only")
    files = sorted(DATA.glob("*/results.json"))
    assert len(files) == 7
    for f in files:
        d = json.loads(f.read_text())
        assert d["schema"] == "hydel.inference_bench.v1"
        assert d["cells"]
        low = f.read_text().lower()
        assert not any(w in low for w in PRICING_WORDS)
        assert chr(36) not in low


def test_cli_main_unknown_command():
    assert cli_main(["nope"]) == 2
