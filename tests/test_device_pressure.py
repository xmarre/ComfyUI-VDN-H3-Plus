from types import SimpleNamespace

import pytest
import torch

from vdn_h3 import device_pressure as dp

G = 1 << 30
GPU = torch.device("cuda:1")


@pytest.fixture(autouse=True)
def enabled(monkeypatch):
    monkeypatch.delenv("VDN_PHYSICAL_ADMISSION", raising=False)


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
    assert dp._available(dp.snapshot(GPU)) == 25 * G
    info.total = 120 * G
    assert dp.snapshot(GPU) is None
    info.total = 96 * G
    stats["active_bytes.all.current"] = 0
    assert dp.snapshot(GPU) is None
    stats.clear()
    assert dp.snapshot(GPU) is None


@pytest.fixture
def encoder(monkeypatch):
    cls = type("MiniMaxH3TEModel_", (), {"__module__": "comfy.text_encoders.minimax"})
    state = SimpleNamespace(resident=15*G, moves=[], host=24*G, free=23*G)
    def offload(cpu, size):
        assert cpu.type == "cpu"
        state.moves.append(size)
        state.resident -= size
        state.free += size
        return size
    patcher = SimpleNamespace(model=cls(), offload_device=torch.device("cpu"),
                              is_dynamic=lambda: False, loaded_size=lambda: state.resident,
                              partially_unload=offload)
    state.entry = SimpleNamespace(model=patcher, device=GPU, currently_used=False, is_dead=lambda: False)
    monkeypatch.setattr(dp.mm, "current_loaded_models", [state.entry])
    monkeypatch.setattr(dp.mm, "minimum_inference_memory", lambda: G)
    monkeypatch.setattr(dp.mm, "get_free_memory", lambda dev: state.host)
    monkeypatch.setattr(dp, "snapshot", lambda dev: dict(nvml_free=state.free, reusable=2*G))
    return state


def check(protected=(), runtime=None):
    return dp.protect_workspace(GPU, protected, 30*G, runtime, False)


def test_partial_reclaim_and_warm_reuse(encoder):
    result = check()
    assert result["status"] == "recovered"
    assert result["encoder_after"] == 10*G
    assert check()["status"] == "sufficient"
    assert encoder.moves == [5*G]
    encoder.free -= G
    assert check()["requested"] == G


@pytest.mark.parametrize("reason", ["busy", "active", "protected", "other", "dynamic", "dead",
                                    "cpu", "off", "missing", "alien", "recovered"])
def test_preserve_models(monkeypatch, encoder, reason):
    entry = encoder.entry
    if reason == "active":
        entry.currently_used = True
    if reason == "other":
        entry.device = torch.device("cuda:0")
    if reason == "dynamic":
        entry.model.is_dynamic = lambda: True
    if reason == "dead":
        entry.model = None
    if reason == "cpu":
        encoder.host = G
    if reason == "off":
        monkeypatch.setenv("VDN_PHYSICAL_ADMISSION", "0")
    if reason == "missing":
        monkeypatch.setattr(dp, "snapshot", lambda dev: None)
    if reason == "alien":
        entry.model.model = object()
    if reason == "recovered":
        samples = iter([dict(nvml_free=G, reusable=0), dict(nvml_free=30*G, reusable=0)])
        monkeypatch.setattr(dp, "snapshot", lambda dev: next(samples))
    runtime = SimpleNamespace(try_release_retained=lambda: None) if reason == "busy" else None
    check([entry] if reason == "protected" else [], runtime)
    assert not encoder.moves


def test_host_limit_stops_after_one_pass(encoder):
    encoder.host = 3*G
    assert check()["status"] == "shortfall"
    assert encoder.moves == [2*G]


def test_revalidate_after_host_probe(monkeypatch, encoder):
    def on_read(device):
        encoder.entry.currently_used = True
        return 24*G
    monkeypatch.setattr(dp.mm, "get_free_memory", on_read)
    assert check()["status"] == "changed"
    assert not encoder.moves
