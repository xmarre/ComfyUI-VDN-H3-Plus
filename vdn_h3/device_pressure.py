"""Optional device-wide check after Core has admitted a retained H3 sampler."""
from __future__ import annotations

import ctypes
import logging
import os
import time
import uuid

import torch

import comfy.model_management as mm

_log = logging.getLogger("comfy.vdn")


def enabled():
    return os.environ.get("VDN_PHYSICAL_ADMISSION") != "0"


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


def shared_reserve():
    """Return Core's reserve for other applications on this device.

    Under WSL the device also serves the Windows desktop, but Core applies its
    smaller Linux reserve. Use Core's Windows value unless the user set one.
    """
    reserve = mm.extra_reserved_memory()
    is_wsl = getattr(mm, "is_wsl", None)
    if callable(is_wsl) and is_wsl() and getattr(mm.args, "reserve_vram", None) is None:
        return max(reserve, (700 if mm.total_vram > 15 * 1024 else 600) * 1024 * 1024)
    return reserve


def _available(sample):
    # cudaMallocAsync reports pool slack, not how much of a future sequence
    # of large allocations can actually reuse it across streams. Count that
    # slack in Core admission only. NVML sees it once the driver releases it.
    if sample.get("backend") == "cudaMallocAsync":
        return sample["nvml_free"]
    return sample["nvml_free"] + sample["reusable"]


def _encoder(device, protected):
    entries = tuple(mm.current_loaded_models)
    # Clones share one module, so moving an idle clone moves the active one.
    busy = [entry.model for entry in (*protected, *entries)
            if entry in protected or getattr(entry, "currently_used", True)]
    for entry in entries:
        patcher = entry.model
        if (patcher is None or entry.device != device or entry in protected
                or getattr(entry, "currently_used", True) or entry.is_dead()):
            continue
        cls = type(patcher.model)
        if (cls.__module__ == "comfy.text_encoders.minimax"
                and cls.__name__ == "MiniMaxH3TEModel_"
                and getattr(patcher.offload_device, "type", None) == "cpu"
                and callable(getattr(patcher, "is_dynamic", None)) and not patcher.is_dynamic()
                and not any(patcher.is_clone(other) for other in busy)):
            return patcher
    return None


def _offload_margin(encoder):
    """Reserved space for module rounding and buffer growth.

    Core stops after the module that crosses the request, and adds the growth
    of its transfer buffer to the request.
    """
    modules = encoder._load_list()
    largest = max((size for _, size, *_ in modules), default=0)
    staged = max((cost for cost, *_ in modules), default=0) + mm.NUM_STREAMS * largest
    buffer = encoder.model.model_offload_buffer_memory
    margin = max(mm.minimum_inference_memory(), buffer)
    return margin + largest + max(0, staged - buffer)


def protect_workspace(device, protected, workspace, runtime, already_reclaimed, *, pool_credit=0):
    """Best-effort physical margin. Keep Core's independent allocator admission mandatory.

    ``pool_credit`` is the largest number of idle pool bytes that may count as
    available after a trim. Use the bytes that an earlier run of this stage reused.
    """
    if not enabled():
        result = {"status": "disabled"}
        if tracing():
            result.update(before=snapshot(device), workspace=workspace)
        return result
    before = snapshot(device)
    if before is None:
        return {"status": "unavailable"}
    result = dict(before=before, workspace=workspace, status="sufficient",
                  available_before=_available(before),
                  supply="nvml_only" if before.get("backend") == "cudaMallocAsync" else "nvml_plus_reusable")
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
    # Return the idle pool first. Otherwise its bytes would be replaced by
    # encoder weights that did not have to move.
    if current.get("backend") == "cudaMallocAsync" and current["reusable"] > 0:
        mm.soft_empty_cache()
        current = snapshot(device)
        result["after_pool_trim"] = current
        if current is None or current.get("backend") != "cudaMallocAsync":
            result["status"] = "unavailable"
            return result
        deficit = workspace - _available(current)
        if deficit > 0 and pool_credit > 0:
            result["pool_credit"] = min(pool_credit, current["reusable"])
            deficit -= result["pool_credit"]
        if deficit <= 0:
            result["status"] = "pool_recovered"
            return result
    result["deficit"] = deficit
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
    # A finite partial unload cannot fall through LoadedModel.model_unload to
    # a full detach.
    try:
        margin = _offload_margin(encoder)
        request = min(deficit, min(host, resident) - margin)
    except (AttributeError, TypeError, ValueError):
        result["status"] = "unknown_module_budget"
        return result
    # A partial request must leave space for the transfer buffer and
    # module rounding. If even the whole idle encoder cannot close the
    # physical gap, Core can offload it directly without that GPU reserve.
    full = (current.get("backend") == "cudaMallocAsync" and resident > 0
            and deficit >= resident and host >= resident + margin)
    if not full and request <= 0:
        result["status"] = "limited"
        return result
    # Do not act on a binding that changed while checking the host budget.
    if _encoder(device, protected) is not encoder or encoder.loaded_size() != resident:
        result["status"] = "changed"
        return result
    if full:
        entries = [item for item in mm.current_loaded_models if item.model is encoder]
        if len(entries) != 1 or not callable(getattr(entries[0], "model_unload", None)):
            result["status"] = "changed"
            return result
        entry = entries[0]
        result.update(requested=resident, full_offload=True)
        if not entry.model_unload():
            raise RuntimeError("Core did not complete the idle encoder offload")
        # Match Core's removal by identity. Detach callbacks can reorder entries.
        mm.current_loaded_models[:] = [item for item in mm.current_loaded_models if item is not entry]
        moved = resident
    else:
        result["requested"] = request
        try:
            moved = encoder.partially_unload(encoder.offload_device, request)
        except Exception as exc:
            # Core commits its residency count after the last module. An interrupted
            # move leaves a layer split across devices that the next load would skip,
            # so return the whole encoder to its offload device as Core does when a
            # partial load fails. An encoder that cannot be detached is unusable.
            _log.warning("[vdn] text encoder offload failed, detaching it: %s: %s", type(exc).__name__, exc)
            encoder.detach()
            moved = resident
            result["error"] = type(exc).__name__
    # The weights are in PyTorch's cache now. Blocks of that size cannot serve a
    # multi-GiB activation, and a driver that overcommits does not make PyTorch
    # drop them first. Return them, or the device usage does not go down.
    if moved > 0:
        mm.soft_empty_cache()
    after = snapshot(device)
    result.update(moved=moved, encoder_after=encoder.loaded_size(),
                  after=after, status="offload_error" if "error" in result
                  else "recovered" if after and _available(after) + (
                      min(pool_credit, after["reusable"])) >= workspace
                  else "unconfirmed" if after is None else "shortfall")
    return result
