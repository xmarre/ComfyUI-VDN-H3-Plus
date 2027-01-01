"""Read-only device counters for retained H3 sampling traces."""
from __future__ import annotations

import ctypes
import os
import time
import uuid

import torch

def tracing():
    return os.environ.get("H3_LIFECYCLE_TRACE", "").strip().lower() not in ("", "0", "false", "off", "no")


class _Memory(ctypes.Structure):
    _fields_ = [(name, ctypes.c_ulonglong) for name in ("total", "free", "used")]


def _nvml_memory(device):
    # CUDA ordinals can be filtered or reordered. Never substitute an ordinal
    # or the parent of a MIG partition when the CUDA UUID cannot be resolved.
    raw = str(torch.cuda.get_device_properties(device).uuid)
    identifier = ("GPU-" + str(uuid.UUID(raw.lower().removeprefix("gpu-")))).encode("ascii")
    for path in ("libnvidia-ml.so.1", "/usr/lib/wsl/lib/libnvidia-ml.so.1", "nvml.dll"):
        try:
            lib = ctypes.CDLL(path)
            break
        except OSError:
            continue
    else:
        return None
    shutdown = lib.nvmlShutdown
    if lib.nvmlInit_v2() != 0:
        return None
    try:
        handle = ctypes.c_void_p()
        if lib.nvmlDeviceGetHandleByUUID(identifier, ctypes.byref(handle)) or not handle.value:
            return None
        info = _Memory()
        if lib.nvmlDeviceGetMemoryInfo(handle, ctypes.byref(info)):
            return None
        if info.total > 0 and info.free + info.used == info.total:
            return info
    finally:
        shutdown()


def snapshot(device):
    """Read adjacent counters. No device synchronization, retained handle or cached sample."""
    if not torch.cuda.is_available() or torch.version.hip is not None:
        return None
    try:
        info = _nvml_memory(device)
        backend = torch.cuda.get_allocator_backend()
        if info is None or backend not in ("native", "cudaMallocAsync"):
            return None
        free, total = torch.cuda.mem_get_info(device)
        stats = torch.cuda.memory_stats(device)
        reserved = stats["reserved_bytes.all.current"]
        active = stats["active_bytes.all.current"]
        allocated = stats["allocated_bytes.all.current"]
        split = stats["inactive_split_bytes.all.current"]
        # A parent device or an incompatible memory domain is not a useful
        # pressure signal. Allow for driver-reserved framebuffer space.
        if (not 0 <= free <= total or abs(total - info.total) > total // 20
                or not 0 <= allocated <= active <= reserved <= total
                or not 0 <= split <= reserved - active or info.used < active):
            return None
        return dict(t_ns=time.perf_counter_ns(), backend=backend, nvml_free=info.free, nvml_total=info.total, cuda_free=free,
                    cuda_total=total, allocated=allocated, active=active,
                    reserved=reserved, split=split, reusable=max(0, min(reserved, info.used) - active - split))
    except Exception:
        # NVML, UUID, and allocator statistics are optional on older builds.
        return None
