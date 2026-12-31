"""Optional device-wide check after Core has admitted a retained H3 sampler."""
from __future__ import annotations

import ctypes
import os
import time
import uuid

import torch

import comfy.model_management as mm


def tracing():
    return os.environ.get("H3_LIFECYCLE_TRACE", "").strip().lower() not in ("", "0", "false", "off", "no")


class _Memory(ctypes.Structure):
    _fields_ = [(name, ctypes.c_ulonglong) for name in ("total", "free", "used")]


def _nvml_memory(device):
    # CUDA ordinals can be filtered or reordered. Never substitute an ordinal
    # or the parent of a MIG partition when the CUDA UUID cannot be resolved.
    raw = str(torch.cuda.get_device_properties(device).uuid)
    identifier = ("GPU-" + str(uuid.UUID(raw.removeprefix("GPU-")))).encode("ascii")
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


def _available(sample):
    return sample["nvml_free"] + sample["reusable"]


def _encoder(device, protected):
    for entry in tuple(mm.current_loaded_models):
        patcher = entry.model
        if (patcher is None or entry.device != device or entry in protected
                or getattr(entry, "currently_used", True) or entry.is_dead()):
            continue
        cls = type(patcher.model)
        if (cls.__module__ == "comfy.text_encoders.minimax"
                and cls.__name__ == "MiniMaxH3TEModel_"
                and getattr(patcher.offload_device, "type", None) == "cpu"
                and callable(getattr(patcher, "is_dynamic", None)) and not patcher.is_dynamic()):
            return patcher
    return None


def protect_workspace(device, protected, workspace, runtime, already_reclaimed):
    """Best-effort physical margin. Keep Core's independent allocator admission mandatory."""
    if os.environ.get("VDN_PHYSICAL_ADMISSION") == "0":
        return {"status": "disabled"}
    before = snapshot(device)
    if before is None:
        return {"status": "unavailable"}
    result = dict(before=before, workspace=workspace, status="sufficient")
    if _available(before) >= workspace:
        return result
    if runtime is not None and not already_reclaimed:
        if runtime.try_release_retained() is None:
            result["status"] = "busy"
            return result
    # Confirm the deficit, including any newly reusable blocks. Do not
    # convert a transient drop or a stale first reading into an eviction.
    current = snapshot(device)
    result["confirmed"] = current
    if current is None:
        result["status"] = "unavailable"
        return result
    deficit = workspace - _available(current)
    if deficit <= 0:
        return result
    encoder = _encoder(device, protected)
    if encoder is None:
        result["status"] = "no_idle_encoder"
        return result
    resident = encoder.loaded_size()
    try:
        host = mm.get_free_memory(torch.device("cpu"))
    except Exception:
        result["status"] = "unknown_host_budget"
        return result
    result.update(host_available=host, encoder_before=resident)
    # Leave room for module rounding and offload staging. A finite partial
    # unload cannot fall through LoadedModel.model_unload to full detach.
    margin = max(mm.minimum_inference_memory(), getattr(encoder.model, "model_offload_buffer_memory", 0))
    request = min(deficit, resident - margin, host - margin)
    if request <= 0:
        result["status"] = "limited"
        return result
    # Do not act on a binding that changed while checking the host budget.
    if _encoder(device, protected) is not encoder or encoder.loaded_size() != resident:
        result["status"] = "changed"
        return result
    moved = encoder.partially_unload(encoder.offload_device, request)
    after = snapshot(device)
    result.update(requested=request, moved=moved, encoder_after=encoder.loaded_size(),
                  after=after, status="recovered" if after and _available(after) >= workspace
                  else "unconfirmed" if after is None else "shortfall")
    return result
