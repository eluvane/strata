"""Sample a lab process independently of MVCC counters. Missing data stays null."""

import ctypes as c
import os
import shutil
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path

from analyze import decode


def linux_memory(pid):
    def values(path):
        result = {}
        try:
            for line in Path(path).read_text().splitlines():
                key, _, content = line.partition(":")
                if content.endswith(" kB"):
                    result[key] = int(content.split()[0]) * 1024
        except (OSError, ValueError):
            pass
        return result

    status = values(f"/proc/{pid}/status")
    system = values("/proc/meminfo")
    used = None
    if "MemTotal" in system and "MemAvailable" in system:
        used = system["MemTotal"] - system["MemAvailable"]
    return status.get("VmRSS"), status.get("VmHWM"), used


def windows_memory(pid):
    class Counters(c.Structure):
        _fields_ = [
            ("cb", c.c_uint32),
            ("faults", c.c_uint32),
            ("peak", c.c_size_t),
            ("working", c.c_size_t),
            ("rest", c.c_size_t * 6),
        ]

    class Memory(c.Structure):
        _fields_ = [
            ("length", c.c_uint32),
            ("load", c.c_uint32),
            ("total", c.c_uint64),
            ("available", c.c_uint64),
            ("rest", c.c_uint64 * 5),
        ]

    kernel = c.WinDLL("kernel32", use_last_error=True)
    kernel.OpenProcess.argtypes = [c.c_uint32, c.c_int, c.c_uint32]
    kernel.OpenProcess.restype = c.c_void_p
    kernel.K32GetProcessMemoryInfo.argtypes = [c.c_void_p, c.POINTER(Counters), c.c_uint32]
    kernel.CloseHandle.argtypes = [c.c_void_p]
    counters, mem = Counters(), Memory()
    counters.cb, mem.length = c.sizeof(counters), c.sizeof(mem)
    used = mem.total - mem.available if kernel.GlobalMemoryStatusEx(c.byref(mem)) else None
    handle = kernel.OpenProcess(0x0400 | 0x0010, 0, pid)
    if handle:
        try:
            if kernel.K32GetProcessMemoryInfo(handle, c.byref(counters), counters.cb):
                return counters.working, counters.peak, used
        finally:
            kernel.CloseHandle(handle)
    return None, None, used


class ProcessInfo(c.Structure):
    """nvmlProcessInfo_t used by nvmlDeviceGetComputeRunningProcesses_v3."""

    _fields_ = [
        ("pid", c.c_uint32),
        ("used", c.c_uint64),
        ("gpu_instance", c.c_uint32),
        ("compute_instance", c.c_uint32),
    ]


class Device:
    """NVML device-wide framebuffer usage. Never attribute all of it to this process."""

    def __init__(self, info):
        self.driver = None
        self.method = None
        self.handle = c.c_void_p()
        self.nv = None
        self.name = None
        self.reason = None
        if info["backend"] != "hardware":
            self.reason = "driver model"
            return
        identifier = str(uuid.UUID(info["uuid"]))
        names = ["GPU-" + identifier, "MIG-" + identifier]
        try:
            library = "nvml.dll" if os.name == "nt" else "libnvidia-ml.so.1"
            nv = c.CDLL(library)
            if nv.nvmlInit_v2() == 0:
                self.nv = nv
                for name in names:
                    if (
                        hasattr(nv, "nvmlDeviceGetMemoryInfo")
                        and nv.nvmlDeviceGetHandleByUUID(name.encode(), c.byref(self.handle)) == 0
                    ):
                        self.name = name
                        self.method = "NVML device framebuffer used"
                        driver = c.create_string_buffer(128)
                        if nv.nvmlSystemGetDriverVersion(driver, len(driver)) == 0:
                            self.driver = driver.value.decode(errors="replace")
                        break
        except (AttributeError, OSError):
            pass
        if self.method is None and shutil.which("nvidia-smi"):
            for name in names:
                data = self.smi(name)
                if data:
                    self.name = name
                    self.method = "nvidia-smi device memory.used"
                    self.driver = data[0]
                    break
        if self.method is None:
            self.reason = "NVML and nvidia-smi unavailable for this CUDA UUID"

    @staticmethod
    def smi(name):
        try:
            result = subprocess.run(
                [
                    "nvidia-smi",
                    "-i",
                    name,
                    "--query-gpu=driver_version,memory.used",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                check=True,
                timeout=5,
                text=True,
            ).stdout.strip()
            version, amount = (s.strip() for s in result.split(","))
            return version, int(amount) * 1024 * 1024
        except (OSError, subprocess.SubprocessError, ValueError):
            return None

    def used(self):
        if self.method is None:
            return None
        if self.method.startswith("NVML"):
            # nvmlMemory_t (v1): total, free, used in bytes.
            memory = (c.c_uint64 * 3)()
            if self.nv.nvmlDeviceGetMemoryInfo(self.handle, c.byref(memory)) == 0:
                return memory[2]
        else:
            row = self.smi(self.name)
            if row:
                return row[1]
        return None

    def process_used(self, pid):
        # Windows WDDM commonly reports NVML_VALUE_NOT_AVAILABLE here.
        if self.nv is None or not self.name or not self.method.startswith("NVML"):
            return None
        query = getattr(self.nv, "nvmlDeviceGetComputeRunningProcesses_v3", None)
        if query is None:
            return None
        count = c.c_uint(32)
        for _ in range(2):
            rows = (ProcessInfo * count.value)()
            status = query(self.handle, c.byref(count), rows)
            if status == 7 and 0 < count.value <= 65536:  # NVML_ERROR_INSUFFICIENT_SIZE
                continue
            if status != 0:
                return None
            matches = [r.used for r in rows[: count.value] if r.pid == pid]
            if len(matches) == 1 and matches[0] != 2**64 - 1:
                return matches[0]
            return None
        return None

    def close(self):
        if self.nv is not None:
            self.nv.nvmlShutdown()
            self.nv = None


def peak(rows, key):
    return max((row[key] for row in rows if row[key] is not None), default=None)


def summary(samples, device):
    checkpoints = {r["point"]: r for r in samples if r["point"]}

    def delta(start, end):
        out = {}
        for key in ["dedicated_device_used_bytes", "gpu_process_bytes", "process_rss_bytes"]:
            a, b = checkpoints.get(start, {}).get(key), checkpoints.get(end, {}).get(key)
            out[key] = b - a if a is not None and b is not None else None
        return out

    return {
        "residency": "unknown",
        "residency_evidence": "No per-page residency query. Allocation sizes and CUDA free bytes do not prove residency.",
        "dedicated_source": device.method,
        "dedicated_unavailable": device.reason,
        "driver_package": device.driver,
        "sample_count": len(samples),
        "sampled_peak_dedicated_device_bytes": peak(samples, "dedicated_device_used_bytes"),
        "sampled_peak_gpu_process_bytes": peak(samples, "gpu_process_bytes"),
        "peak_process_working_set_bytes": peak(samples, "process_peak_bytes"),
        "sampled_peak_system_used_bytes": peak(samples, "system_used_bytes"),
        "system_source": "Windows working set and physical used"
        if os.name == "nt"
        else "Linux VmRSS/VmHWM and MemTotal minus MemAvailable",
        "caveats": [
            "Device and system totals include other processes. Sampling may miss short peaks.",
            "Working set includes resident aliases. It is not a count of distinct physical pages.",
            "Deltas are observations at synchronized checkpoints, not isolated driver charges.",
        ],
        "context_delta": delta("before_context", "context"),
        "jit_and_scratch_delta": delta("context", "jit_and_scratch"),
        "old_mapping_delta": delta("initial_unmapped_view", "initial"),
        "new_mapping_delta": delta("committed", "both_pinned"),
        "checkpoints": checkpoints,
    }


def demo(command, env, device, timeout=1200):
    """Stop at each POINT until external readings have been taken, also sample between points."""
    memory = windows_memory if sys.platform == "win32" else linux_memory
    samples, lines = [], []
    mutex = threading.Lock()
    finished = threading.Event()
    start = time.monotonic_ns()
    proc = subprocess.Popen(
        command,
        env={**env, "MVCC_CHECKPOINT_ACK": "1"},
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
    )

    def sample(name=None, fields=None):
        with mutex:
            rss, high, system = memory(proc.pid)
            samples.append(
                {
                    "point": name,
                    "elapsed_ns": time.monotonic_ns() - start,
                    "process_rss_bytes": rss,
                    "process_peak_bytes": high,
                    "system_used_bytes": system,
                    "dedicated_device_used_bytes": device.used(),
                    "gpu_process_bytes": device.process_used(proc.pid),
                    "library_and_cuda": fields,
                }
            )

    def background():
        period = 0.25 if device.method and device.method.startswith("nvidia-smi") else 0.05
        while not finished.wait(period):
            sample()

    worker = threading.Thread(target=background, daemon=True)
    watchdog = threading.Timer(timeout, proc.kill)
    watchdog.start()
    worker.start()
    try:
        for line in proc.stdout:
            lines.append(line)
            if line.startswith("POINT\t"):
                _, name, fields = line.rstrip().split("\t", 2)
                details = decode("data\t" + fields)
                sample(name, details)
                print(f"  {name} - {details['live_pages']} live pages", flush=True)
                proc.stdin.write("next\n")
                proc.stdin.flush()
        code = proc.wait()
    finally:
        watchdog.cancel()
        finished.set()
        worker.join()
        if proc.poll() is None:
            proc.kill()
            proc.wait()
        proc.stdin.close()
        proc.stdout.close()
    return code, "".join(lines), samples, summary(samples, device)
