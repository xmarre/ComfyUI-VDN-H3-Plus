from types import SimpleNamespace

import pytest
import torch

import comfy.model_patcher
import comfy.ops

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
    assert dp._available(dp.snapshot(GPU)) == (23 if backend == "cudaMallocAsync" else 25) * G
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
    state = SimpleNamespace(resident=15*G, moves=[], host=24*G, free=23*G, cached=0, trims=0)
    def offload(cpu, size):
        assert cpu.type == "cpu"
        state.moves.append(size)
        state.resident -= size
        state.cached += size  # the allocator keeps the blocks, the driver sees no change
        return size
    def trim():
        state.trims += 1
        state.free += state.cached
        state.cached = 0
    model = cls()
    model.model_offload_buffer_memory = 0
    patcher = SimpleNamespace(model=model, _load_list=lambda: [], offload_device=torch.device("cpu"),
                              is_dynamic=lambda: False, loaded_size=lambda: state.resident,
                              partially_unload=offload)
    patcher.is_clone = lambda other: getattr(other, "model", None) is patcher.model
    state.entry = SimpleNamespace(model=patcher, device=GPU, currently_used=False, is_dead=lambda: False)
    monkeypatch.setattr(dp.mm, "current_loaded_models", [state.entry])
    monkeypatch.setattr(dp.mm, "minimum_inference_memory", lambda: G)
    monkeypatch.setattr(dp.mm, "get_free_memory", lambda dev: state.host)
    monkeypatch.setattr(dp.mm, "soft_empty_cache", trim)
    monkeypatch.setattr(dp, "snapshot", lambda dev: dict(nvml_free=state.free, reusable=2*G + state.cached))
    return state


def check(protected=(), runtime=None):
    return dp.protect_workspace(GPU, protected, 30*G, runtime, False)


def test_partial_reclaim_and_warm_reuse(encoder):
    result = check()
    assert result["status"] == "recovered"
    assert result["encoder_after"] == 10*G
    # The offloaded weights left the process instead of staying cached.
    assert result["after"]["nvml_free"] - result["before"]["nvml_free"] == 5*G
    assert encoder.trims == 1
    assert check()["status"] == "sufficient"
    assert encoder.moves == [5*G] and encoder.trims == 1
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
    assert not encoder.moves and not encoder.trims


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


def test_freed_blocks_that_stay_split_are_a_shortfall(monkeypatch, encoder):
    # Neither the allocator nor the driver can use the freed bytes.
    monkeypatch.setattr(dp, "snapshot", lambda dev: dict(nvml_free=23*G, reusable=2*G))
    result = check()
    assert result["status"] == "shortfall" and result["moved"] == 5*G


@pytest.mark.parametrize("order", [1, -1])
@pytest.mark.parametrize("reason", ["protected", "active"])
def test_clone_of_a_busy_encoder_is_not_moved(monkeypatch, encoder, reason, order):
    idle = encoder.entry
    clone = SimpleNamespace(**vars(idle.model))
    busy = SimpleNamespace(model=clone, device=GPU, currently_used=reason == "active", is_dead=lambda: False)
    monkeypatch.setattr(dp.mm, "current_loaded_models", [idle, busy][::order])
    assert check([busy] if reason == "protected" else [])["status"] == "no_idle_encoder"
    busy.currently_used = False
    assert check()["status"] == "recovered"


def test_unknown_module_sizes_leave_the_encoder_alone(encoder):
    del encoder.entry.model._load_list
    assert check()["status"] == "unknown_module_budget"
    assert not encoder.moves


@pytest.fixture
def core_encoder(monkeypatch):
    """A Core ModelPatcher with ascending layer sizes from 16 to 256 KiB."""
    cpu = torch.device("cpu")

    class MiniMaxH3TEModel_(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = torch.nn.ModuleList(
                comfy.ops.disable_weight_init.Linear(64, 64 * n, bias=False) for n in range(1, 17))
            for layer in self.layers:
                torch.nn.init.normal_(layer.weight)
            self.device = cpu

        def forward(self, x):
            return [layer(x) for layer in self.layers]

    MiniMaxH3TEModel_.__module__ = "comfy.text_encoders.minimax"
    patcher = comfy.model_patcher.ModelPatcher(MiniMaxH3TEModel_(), cpu, cpu)
    entry = dp.mm.LoadedModel(patcher)
    entry.model_load()
    entry.device, entry.currently_used = GPU, False
    monkeypatch.setattr(dp.mm, "current_loaded_models", [entry])
    monkeypatch.setattr(dp.mm, "minimum_inference_memory", lambda: 0)
    monkeypatch.setattr(dp.mm, "NUM_STREAMS", 2)
    monkeypatch.setattr(dp.mm, "soft_empty_cache", lambda: None)
    monkeypatch.setattr(dp.mm, "get_free_memory", lambda dev: G)
    size = patcher.loaded_size()
    monkeypatch.setattr(dp, "snapshot", lambda dev: dict(nvml_free=size - patcher.loaded_size(), reusable=0))
    yield patcher
    if entry.model_finalizer is not None:
        entry.model_finalizer.detach()


def protect_core(workspace):
    return dp.protect_workspace(GPU, (), workspace, None, False)


@pytest.mark.parametrize("host", [1100 << 10, 1200 << 10, 1500 << 10, G])
def test_core_module_rounding_stays_within_the_margins(monkeypatch, core_encoder, host):
    monkeypatch.setattr(dp.mm, "get_free_memory", lambda dev: host)
    resident = core_encoder.loaded_size()
    result = protect_core(G)
    assert result["moved"] > 0
    assert result["requested"] <= result["moved"] <= min(host, resident)
    assert core_encoder.loaded_size() == resident - result["moved"] > 0


def test_core_clone_with_active_owner(monkeypatch, core_encoder):
    clone = core_encoder.clone()
    active = dp.mm.LoadedModel(clone)
    monkeypatch.setattr(dp.mm, "current_loaded_models", [*dp.mm.current_loaded_models, active])
    assert active.currently_used
    assert protect_core(1 << 16)["status"] == "no_idle_encoder"


@pytest.mark.parametrize("failing_layer", [0, 2])
def test_interrupted_core_offload_leaves_a_loadable_encoder(monkeypatch, core_encoder, failing_layer):
    x = torch.randn(3, 64)
    expected = core_encoder.model(x)
    resident = core_encoder.loaded_size()
    calls = []

    def move(module, device):
        calls.append(module)
        if len(calls) == failing_layer + 1:
            raise RuntimeError("offload failed")
        return original(module, device)

    original = comfy.model_patcher.move_weight_functions
    monkeypatch.setattr(comfy.model_patcher, "move_weight_functions", move)
    result = protect_core(400 << 10)
    assert result["status"] == "offload_error" and result["error"] == "RuntimeError"
    assert result["moved"] == resident and result["encoder_after"] == 0
    assert core_encoder.loaded_size() == 0

    entry, = dp.mm.current_loaded_models
    entry.device = torch.device("cpu")
    entry.model_load()
    assert core_encoder.loaded_size() == resident
    assert all(layer.comfy_patched_weights for layer in core_encoder.model.layers)
    for actual, reference in zip(core_encoder.model(x), expected):
        torch.testing.assert_close(actual, reference, rtol=0, atol=0)


def test_retained_target_when_allocator_and_device_disagree(monkeypatch, encoder):
    workspace = 15676168400
    target = workspace + 10 * G
    nvml, cuda, reusable = 20002992128, 21619994624, 4886271040
    assert workspace < nvml + reusable < target < cuda + reusable
    encoder.free = nvml
    monkeypatch.setattr(dp, "snapshot", lambda dev: dict(
        nvml_free=encoder.free, cuda_free=cuda, reusable=reusable + encoder.cached))
    result = dp.protect_workspace(GPU, (), target, None, False)
    assert result["status"] == "recovered"
    assert encoder.moves == [target - nvml - reusable]
    assert dp.protect_workspace(GPU, (), target, None, False)["status"] == "sufficient"
    assert encoder.trims == 1


def test_async_requires_driver_headroom_after_encoder_move(monkeypatch, encoder):
    target = 26413586640
    encoder.free = 19980509184
    idle = 5115874408
    monkeypatch.setattr(dp, "snapshot", lambda dev: dict(
        backend="cudaMallocAsync", nvml_free=encoder.free, reusable=idle + encoder.cached))
    result = dp.protect_workspace(GPU, (), target, None, False)
    assert encoder.moves == [6433077456] and encoder.trims == 2
    assert result["supply"] == "nvml_only" and result["status"] == "recovered"
    assert dp._available(dict(backend="cudaMallocAsync", nvml_free=23805714432,
                              reusable=2798226392)) < target


@pytest.mark.parametrize("release", [True, False])
def test_warm_async_pool_must_return_capacity_before_credit(monkeypatch, encoder, release):
    encoder.cached = 10*G if release else 0
    monkeypatch.setattr(dp, "snapshot", lambda dev: dict(
        backend="cudaMallocAsync", nvml_free=encoder.free, reusable=10*G))
    result = check()
    assert result["status"] == ("pool_recovered" if release else "recovered")
    assert encoder.moves == ([] if release else [7*G])
    assert encoder.trims == (1 if release else 2)


def test_async_full_idle_offload_and_reload(monkeypatch, core_encoder):
    patcher = core_encoder
    size = patcher.loaded_size()
    other = SimpleNamespace(model=object(), device=torch.device("cpu"), currently_used=False)
    dp.mm.current_loaded_models.append(other)
    monkeypatch.setattr(dp, "snapshot", lambda dev: dict(
        backend="cudaMallocAsync", nvml_free=size - patcher.loaded_size(), reusable=0))
    result = protect_core(2 * size)
    assert result["full_offload"] and result["moved"] == size
    assert result["status"] == "shortfall" and result["encoder_after"] == 0
    assert dp.mm.current_loaded_models == [other]
    entry = dp.mm.LoadedModel(patcher)
    entry.model_load()
    assert patcher.loaded_size() == size
    entry.model_unload()


def test_async_full_offload_obeys_host_budget(monkeypatch, encoder):
    encoder.host = 8 * G
    encoder.free = 5 * G
    monkeypatch.setattr(dp, "snapshot", lambda dev: dict(
        backend="cudaMallocAsync", nvml_free=encoder.free, reusable=0))
    result = check()
    assert "full_offload" not in result and encoder.moves == [7 * G]


@pytest.mark.parametrize("trace", [False, True])
def test_disabled_check_only_reads_counters(monkeypatch, trace):
    monkeypatch.setenv("VDN_PHYSICAL_ADMISSION", "0")
    monkeypatch.setenv("H3_LIFECYCLE_TRACE", "1" if trace else "0")
    sample = {"nvml_free": 0}
    monkeypatch.setattr(dp, "snapshot", lambda device: sample)
    monkeypatch.setattr(dp, "_encoder", lambda *_: pytest.fail("encoder selected for offload"))
    monkeypatch.setattr(dp.mm, "soft_empty_cache", lambda *_: pytest.fail("allocator trimmed"))
    runtime = SimpleNamespace(try_release_retained=lambda: pytest.fail("scratch released"))
    result = dp.protect_workspace(GPU, (), 35 * G, runtime, False)
    assert result["status"] == "disabled"
    assert result.get("before") == (sample if trace else None)


@pytest.mark.parametrize("credit,moves", [(2909 * 10**6, []), (10**9, [443 * 10**6]), (0, [1443 * 10**6])])
def test_known_workspace_keeps_an_encoder_that_fits(monkeypatch, encoder, credit, moves):
    # An idle pool hides the free memory until it is trimmed.
    pool = SimpleNamespace(free=3114 * 10**6, reusable=15559 * 10**6)

    def trim():
        pool.free, pool.reusable = 15757 * 10**6 + sum(encoder.moves), 2909 * 10**6

    monkeypatch.setattr(dp.mm, "soft_empty_cache", trim)
    monkeypatch.setattr(dp, "snapshot", lambda dev: dict(
        backend="cudaMallocAsync", nvml_free=pool.free, reusable=pool.reusable))
    result = dp.protect_workspace(GPU, (), 17200 * 10**6, None, False, pool_credit=credit)
    assert encoder.moves == moves
    assert result["status"] == ("recovered" if moves else "pool_recovered")


def test_pool_credit_moves_only_the_rest(monkeypatch, encoder):
    monkeypatch.setattr(dp, "snapshot", lambda dev: dict(
        backend="cudaMallocAsync", nvml_free=encoder.free, reusable=2*G + encoder.cached))
    result = dp.protect_workspace(GPU, (), 30*G, None, False, pool_credit=2*G)
    assert encoder.moves == [5*G] and result["status"] == "recovered"


def test_larger_stage_fits_when_the_pool_cannot_reuse_idle_blocks(monkeypatch, encoder):
    """The first larger stage scales a smaller one and reuses none of its idle blocks."""
    from vdn_h3.workspace import StageWorkspace

    smaller, larger = (True, "high", 1), (True, "high", 2)
    sizes = StageWorkspace()
    sizes.record(smaller, 30*G, 16*G)
    sizes.record_pool(smaller, G // 2, 6*G)
    demand, source = sizes.predict(larger, 40*G)
    growth, credit = sizes.pool(larger, 40*G)
    assert source == "scaled" and credit == 0
    encoder.free, idle = 19*G, int(2.7*G)
    monkeypatch.setattr(dp, "snapshot", lambda dev: dict(
        backend="cudaMallocAsync", nvml_free=encoder.free, reusable=idle + encoder.cached))
    dp.protect_workspace(GPU, (), demand + growth, None, False, pool_credit=credit)
    # The pool grows by the whole need, because no idle block fits.
    assert encoder.free >= demand + growth


@pytest.mark.parametrize("wsl,total,user,expected", [
    (False, 24000, None, 400), (True, 24000, None, 700), (True, 12000, None, 600), (True, 24000, 0.25, 400)])
def test_shared_device_reserve(monkeypatch, wsl, total, user, expected):
    monkeypatch.setattr(dp.mm, "is_wsl", lambda: wsl)
    monkeypatch.setattr(dp.mm, "total_vram", total)
    monkeypatch.setattr(dp.mm.args, "reserve_vram", user)
    monkeypatch.setattr(dp.mm, "extra_reserved_memory", lambda: 400 << 20)
    assert dp.shared_reserve() == expected << 20
