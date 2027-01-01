from types import SimpleNamespace

import pytest
import torch

from vdn_h3 import device_pressure as dp

G = 1 << 30
GPU = torch.device("cuda:1")


def test_lookup_uses_cuda_uuid_and_balances_init(monkeypatch):
    identifier = "f0b4a1f2-6af2-45ad-9436-05ab50cc9928"
    calls = []

    class Library:
        def nvmlInit_v2(self):
            return 0

        def nvmlDeviceGetHandleByUUID(self, name, ptr):
            calls.append(name)
            ptr._obj.value = 123
            return 0

        def nvmlDeviceGetMemoryInfo(self, handle, ptr):
            assert handle.value == 123
            ptr._obj.total, ptr._obj.free, ptr._obj.used = 96, 20, 76
            return 0

        def nvmlShutdown(self):
            calls.append("shutdown")

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "4,2")
    monkeypatch.setattr(dp.ctypes, "CDLL", lambda _: Library())
    monkeypatch.setattr(torch.cuda, "get_device_properties",
                        lambda device: SimpleNamespace(uuid={GPU: identifier}[device]))
    assert dp._nvml_memory(GPU).free == 20
    assert calls == [("GPU-" + identifier).encode(), "shutdown"]
    calls.clear()
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda device: SimpleNamespace(uuid="gpu-" + identifier.upper()))
    assert dp._nvml_memory(GPU).free == 20
    assert calls[0] == ("GPU-" + identifier).encode()
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda device: SimpleNamespace(uuid="MIG-" + identifier))
    with pytest.raises(ValueError):
        dp._nvml_memory(GPU)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda device: SimpleNamespace(uuid=identifier))
    monkeypatch.setattr(Library, "nvmlDeviceGetMemoryInfo", lambda *_: 3)
    assert dp._nvml_memory(GPU) is None
    assert calls[-1] == "shutdown"


@pytest.mark.parametrize("backend", ["native", "cudaMallocAsync"])
def test_accounting(monkeypatch, backend):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_allocator_backend", lambda: backend)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda dev: (46 * G, 96 * G))
    info = dp._Memory(96 * G, 23 * G, 73 * G)
    monkeypatch.setattr(dp, "_nvml_memory", lambda dev: info)
    stats = {"reserved_bytes.all.current": 45 * G, "allocated_bytes.all.current": 40 * G,
             "active_bytes.all.current": 42 * G, "inactive_split_bytes.all.current": G}
    monkeypatch.setattr(torch.cuda, "memory_stats", lambda dev: stats)
    sample = dp.snapshot(GPU)
    assert sample["nvml_free"] == 23 * G
    assert sample["reusable"] == 2 * G
    info.total = 120 * G
    assert dp.snapshot(GPU) is None
    info.total = 96 * G
    stats["active_bytes.all.current"] = 0
    assert dp.snapshot(GPU) is None
    stats.clear()
    assert dp.snapshot(GPU) is None
