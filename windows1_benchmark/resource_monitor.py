from __future__ import annotations

import os
import threading
import time

import psutil


class ResourceMonitor:
    def __init__(self, interval=0.5):
        self.interval = interval
        self.samples = []
        self.stop_event = threading.Event()
        self.process = psutil.Process(os.getpid())
        self.nvml = None
        try:
            import pynvml
            pynvml.nvmlInit()
            self.nvml = pynvml
            self.gpu = pynvml.nvmlDeviceGetHandleByIndex(0)
        except Exception:
            self.nvml = None

    def _sample(self):
        while not self.stop_event.wait(self.interval):
            row = {"time": time.time(), "cpu_percent": psutil.cpu_percent(),
                   "process_ram_mb": self.process.memory_info().rss / 2**20,
                   "system_ram_percent": psutil.virtual_memory().percent,
                   "gpu_percent": None, "gpu_memory_mb": None}
            if self.nvml:
                try:
                    row["gpu_percent"] = self.nvml.nvmlDeviceGetUtilizationRates(self.gpu).gpu
                    row["gpu_memory_mb"] = self.nvml.nvmlDeviceGetMemoryInfo(self.gpu).used / 2**20
                except Exception:
                    pass
            self.samples.append(row)

    def __enter__(self):
        self.thread = threading.Thread(target=self._sample, daemon=True); self.thread.start(); return self

    def __exit__(self, *args):
        self.stop_event.set(); self.thread.join()

    def summary(self):
        def stats(key):
            values = [r[key] for r in self.samples if r[key] is not None]
            return {"mean": sum(values) / len(values), "peak": max(values)} if values else {"mean": None, "peak": None}
        return {key: stats(key) for key in ("cpu_percent", "process_ram_mb", "system_ram_percent", "gpu_percent", "gpu_memory_mb")}
