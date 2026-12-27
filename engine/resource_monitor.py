"""engine/resource_monitor.py — CPU/RAM sampling during test execution (Phase 6).

Per the master KT document sections 31/34: capture average and peak resource
utilisation per execution (the doc's metrics include peak RAM; GPU memory is
N/A on this CPU-only laptop and is reported as such, never invented).

Usage:
    mon = ResourceMonitor()
    with mon.measure():
        resp = client.chat(...)
    record["resources"] = mon.last          # {before, after, peak}
"""

import threading
import time

try:
    import psutil
except ImportError:  # pragma: no cover - psutil is a Phase-1 requirement
    psutil = None


class ResourceMonitor:
    def __init__(self, sample_interval=0.25):
        self.sample_interval = sample_interval
        self._proc = psutil.Process() if psutil else None
        self._stop = threading.Event()
        self._thread = None
        self.peak_rss_mb = 0.0
        self.last = {}

    def snapshot(self):
        if psutil is None:
            return {"available": False}
        vm = psutil.virtual_memory()
        snap = {
            "available": True,
            "cpu_percent": psutil.cpu_percent(interval=0.05),
            "ram_used_mb": round(vm.used / 1e6, 1),
            "ram_total_mb": round(vm.total / 1e6, 1),
            "ram_percent": round(vm.percent, 1),
            "process_rss_mb": round(self._proc.memory_info().rss / 1e6, 1),
        }
        return snap

    def _sample_loop(self):
        while not self._stop.wait(self.sample_interval):
            try:
                rss = self._proc.memory_info().rss / 1e6
                self.peak_rss_mb = max(self.peak_rss_mb, rss)
            except Exception:  # pylint: disable=broad-except
                break

    def measure(self):
        return _Measure(self)


class _Measure:
    def __init__(self, mon):
        self.mon = mon

    def __enter__(self):
        m = self.mon
        m._before = m.snapshot()  # pylint: disable=protected-access
        m.peak_rss_mb = m._before.get("process_rss_mb", 0.0)  # pylint: disable=protected-access
        m._stop.clear()  # pylint: disable=protected-access
        if m._proc is not None:
            m._thread = threading.Thread(target=m._sample_loop, daemon=True)  # pylint: disable=protected-access
            m._thread.start()
        return m

    def __exit__(self, exc_type, exc, tb):
        m = self.mon
        m._stop.set()  # pylint: disable=protected-access
        if m._thread:
            m._thread.join(timeout=2)
        after = m.snapshot()
        m.last = {"before": getattr(m, "_before", {}), "after": after,
                  "peak_process_rss_mb": round(m.peak_rss_mb, 1)}  # pylint: disable=protected-access
        return False
