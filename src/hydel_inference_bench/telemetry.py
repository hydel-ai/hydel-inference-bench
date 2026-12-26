"""GPU board telemetry sampler (self-hosted vLLM side only).

Samples nvidia-smi (power, SM/mem clocks, temperature, utilization) in a background thread and
integrates power over each measurement window. If NVML exposes the total-energy counter
(nvmlDeviceGetTotalEnergyConsumption, mJ since driver load) it is read at the window edges and
preferred, with the trace integral kept as a cross-check.

Scope: GPU board only. Tenstorrent/OpenRouter is a hosted API, so joules per token cannot be
measured there; energy is reported for the self-hosted GPU only.
"""

from __future__ import annotations

import shutil
import sys
import subprocess
import threading
import time
from typing import Any

FIELDS = "power.draw,clocks.sm,clocks.mem,temperature.gpu,utilization.gpu"
SCOPE_NOTE = "GPU board energy only (nvidia-smi/NVML); excludes CPU, RAM, fans, PSU and facility overhead."


def _f(x: str) -> float | None:
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


class TelemetrySampler:
    def __init__(self, binary: str = "nvidia-smi", interval_ms: int = 200, gpu_index: int = 0) -> None:
        self.binary = binary
        self.interval_ms = interval_ms
        self.gpu_index = gpu_index
        self.samples: list[tuple[float, float | None, float | None, float | None, float | None, float | None]] = []
        self._proc: subprocess.Popen | None = None
        self._thread: threading.Thread | None = None
        self.error: str | None = None
        self._nvml = None
        self._handle = None

    @property
    def available(self) -> bool:
        return shutil.which(self.binary) is not None or self.binary.startswith("/")

    def start(self) -> bool:
        if not self.available:
            self.error = f"{self.binary} not found"
            return False
        try:
            launcher = [sys.executable, self.binary] if self.binary.endswith(".py") else [self.binary]
            self._proc = subprocess.Popen(
                [*launcher, f"--query-gpu={FIELDS}", "--format=csv,noheader,nounits",
                 f"-lms", str(self.interval_ms), "-i", str(self.gpu_index)],
                stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True,
            )
        except OSError as exc:
            self.error = f"{type(exc).__name__}: {exc}"
            return False
        self._thread = threading.Thread(target=self._read, daemon=True)
        self._thread.start()
        try:
            import pynvml  # type: ignore

            pynvml.nvmlInit()
            self._nvml = pynvml
            self._handle = pynvml.nvmlDeviceGetHandleByIndex(self.gpu_index)
        except Exception:  # noqa: BLE001
            self._nvml = None
        return True

    def _read(self) -> None:
        assert self._proc and self._proc.stdout
        for line in self._proc.stdout:
            t = time.monotonic()
            parts = [p.strip() for p in line.split(",")]
            if len(parts) < 5:
                continue
            self.samples.append((t, _f(parts[0]), _f(parts[1]), _f(parts[2]), _f(parts[3]), _f(parts[4])))

    def energy_counter_mj(self) -> int | None:
        if not self._nvml:
            return None
        try:
            return int(self._nvml.nvmlDeviceGetTotalEnergyConsumption(self._handle))
        except Exception:  # noqa: BLE001
            return None

    def stop(self) -> None:
        if self._proc:
            self._proc.terminate()
            try:
                self._proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self._proc.kill()

    def window(self, t0: float, t1: float) -> dict[str, Any]:
        s = [x for x in self.samples if t0 <= x[0] <= t1]
        out: dict[str, Any] = {"samples": len(s), "window_s": round(t1 - t0, 3), "scope": SCOPE_NOTE}
        pw = [x for x in s if x[1] is not None]
        if len(pw) >= 2:
            e = 0.0
            for a, b in zip(pw, pw[1:]):
                e += (a[1] + b[1]) / 2.0 * (b[0] - a[0])
            out["trace_energy_j"] = round(e, 3)
            out["mean_power_w"] = round(sum(x[1] for x in pw) / len(pw), 2)
            out["max_power_w"] = round(max(x[1] for x in pw), 2)
        for idx, key in ((2, "mean_sm_clock_mhz"), (3, "mean_mem_clock_mhz"), (4, "max_temp_c"), (5, "mean_util_pct")):
            vals = [x[idx] for x in s if x[idx] is not None]
            if vals:
                out[key] = round(max(vals) if key == "max_temp_c" else sum(vals) / len(vals), 1)
        return out


def energy_for_window(sampler: TelemetrySampler, t0: float, t1: float,
                      mj0: int | None, mj1: int | None) -> dict[str, Any]:
    w = sampler.window(t0, t1)
    if mj0 is not None and mj1 is not None and mj1 >= mj0:
        w["energy_j"] = round((mj1 - mj0) / 1000.0, 3)
        w["energy_source"] = "nvml_total_energy_counter"
    elif "trace_energy_j" in w:
        w["energy_j"] = w["trace_energy_j"]
        w["energy_source"] = "power_trace_integral"
    elif w.get("mean_power_w") is None:
        # Window shorter than ~2 sample intervals: use the samples bracketing the window.
        before = [x for x in sampler.samples if x[0] < t0 and x[1] is not None]
        after = [x for x in sampler.samples if x[0] > t1 and x[1] is not None]
        near = ([before[-1]] if before else []) + [x for x in sampler.samples if t0 <= x[0] <= t1 and x[1] is not None] + ([after[0]] if after else [])
        if near:
            mp = sum(x[1] for x in near) / len(near)
            w["mean_power_w"] = round(mp, 2)
            w["energy_j"] = round(mp * (t1 - t0), 3)
            w["energy_source"] = "mean_power_x_window (short window)"
    return w
