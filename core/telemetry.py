"""Hardware Telemetry: Power, Energy (Joules), and Memory Profiling.

Measures real GPU power draw on NVIDIA CUDA devices (Kaggle T4/P100/V100/A100)
via `pynvml` or `nvidia-smi`, and tracks host RSS / accelerator VRAM usage.
Falls back cleanly on CPU and Apple Silicon MPS when hardware energy counters
require elevated privileges.
"""

from dataclasses import dataclass
import shutil
import subprocess
import threading
import time
from typing import Callable, Optional, Tuple

import psutil
import torch


@dataclass
class TelemetrySample:
    duration_ms: float
    mean_power_w: Optional[float]
    energy_joules: Optional[float]
    peak_vram_mb: Optional[float]
    rss_mb: float
    power_source: str


def _read_gpu_power_pynvml(gpu_index: int = 0) -> Optional[float]:
    try:
        import pynvml  # type: ignore

        pynvml.nvmlInit()
        handle = pynvml.nvmlDeviceGetHandleByIndex(gpu_index)
        mw = pynvml.nvmlDeviceGetPowerUsage(handle)
        return float(mw) / 1000.0
    except Exception:
        return None


def _read_gpu_power_smi(gpu_index: int = 0) -> Optional[float]:
    if shutil.which("nvidia-smi") is None:
        return None
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                f"--id={gpu_index}",
                "--query-gpu=power.draw",
                "--format=csv,noheader,nounits",
            ],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=1.0,
        ).strip()
        val = out.splitlines()[0].strip()
        return float(val)
    except Exception:
        return None


def sample_gpu_power_watts(gpu_index: int = 0) -> Tuple[Optional[float], str]:
    """Reads instantaneous GPU power draw in Watts via pynvml or nvidia-smi."""
    w = _read_gpu_power_pynvml(gpu_index)
    if w is not None:
        return w, "pynvml"
    w = _read_gpu_power_smi(gpu_index)
    if w is not None:
        return w, "nvidia-smi"
    return None, "unavailable"


class EnergyMonitor:
    """Context manager measuring wall-clock duration, GPU energy (J), and memory."""

    def __init__(
        self,
        device: str,
        gpu_index: int = 0,
        poll_interval_sec: float = 0.05,
        fallback_power_w: Optional[float] = None,
    ):
        self.device = device
        self.gpu_index = gpu_index
        self.poll_interval_sec = poll_interval_sec
        self.fallback_power_w = fallback_power_w
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._samples: list[Tuple[float, float]] = []
        self._source: str = "unavailable"
        self._t0: float = 0.0
        self.result: Optional[TelemetrySample] = None

    def _poll_loop(self) -> None:
        while not self._stop.is_set():
            w, src = sample_gpu_power_watts(self.gpu_index)
            if w is not None:
                self._source = src
                self._samples.append((time.perf_counter(), w))
            self._stop.wait(self.poll_interval_sec)

    def __enter__(self) -> "EnergyMonitor":
        if self.device.startswith("cuda") and torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            w0, src = sample_gpu_power_watts(self.gpu_index)
            if w0 is not None:
                self._source = src
                self._samples.append((time.perf_counter(), w0))
            self._thread = threading.Thread(target=self._poll_loop, daemon=True)
            self._thread.start()
        elif self.device == "mps" and hasattr(torch, "mps") and torch.backends.mps.is_available():
            torch.mps.synchronize()

        self._t0 = time.perf_counter()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        if self.device.startswith("cuda") and torch.cuda.is_available():
            torch.cuda.synchronize()
        elif self.device == "mps" and hasattr(torch, "mps") and torch.backends.mps.is_available():
            torch.mps.synchronize()

        t1 = time.perf_counter()
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)

        duration_sec = max(1e-6, t1 - self._t0)
        duration_ms = duration_sec * 1000.0

        mean_power_w: Optional[float] = None
        energy_j: Optional[float] = None
        power_source = self._source

        if self._samples:
            # Trapezoidal integration across collected GPU power samples
            w_final, _ = sample_gpu_power_watts(self.gpu_index)
            if w_final is not None:
                self._samples.append((t1, w_final))
            if len(self._samples) >= 2:
                integrated = 0.0
                for i in range(1, len(self._samples)):
                    dt = self._samples[i][0] - self._samples[i - 1][0]
                    avg_w = 0.5 * (self._samples[i][1] + self._samples[i - 1][1])
                    integrated += dt * avg_w
                # Extrapolate cleanly to total duration if polling started slightly after t0
                sample_span = max(1e-6, self._samples[-1][0] - self._samples[0][0])
                mean_power_w = integrated / sample_span
                energy_j = mean_power_w * duration_sec
            else:
                mean_power_w = self._samples[0][1]
                energy_j = mean_power_w * duration_sec
        elif self.fallback_power_w is not None:
            mean_power_w = self.fallback_power_w
            energy_j = mean_power_w * duration_sec
            power_source = "profile_fallback"

        peak_vram_mb: Optional[float] = None
        if self.device.startswith("cuda") and torch.cuda.is_available():
            peak_vram_mb = torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)

        rss_mb = psutil.Process().memory_info().rss / (1024.0 * 1024.0)
        self.result = TelemetrySample(
            duration_ms=duration_ms,
            mean_power_w=mean_power_w,
            energy_joules=energy_j,
            peak_vram_mb=peak_vram_mb,
            rss_mb=rss_mb,
            power_source=power_source,
        )


def measure_operation(device: str, fn: Callable[[], object], fallback_power_w: Optional[float] = None) -> Tuple[object, TelemetrySample]:
    """Helper executing `fn()` inside `EnergyMonitor` and returning `(result, telemetry)`."""
    with EnergyMonitor(device=device, fallback_power_w=fallback_power_w) as mon:
        out = fn()
    assert mon.result is not None
    return out, mon.result
