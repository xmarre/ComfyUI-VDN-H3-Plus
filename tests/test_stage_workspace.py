from types import SimpleNamespace

import pytest
import torch

import comfy.model_management as management
from comfy.model_patcher import ModelPatcher

from vdn_h3 import hybrid, workspace
from vdn_h3.workspace import SamplingRun, StageWorkspace, active_run

GIB = 1 << 30
LOW = (True, "low", (1, 1, 100), 10)
HIGH = (True, "high", (1, 1, 200), 6)


class Allocator:
    def __init__(self, allocated=20 * GIB):
        self.allocated = self.peak = allocated
        self.pool = self.pool_peak = allocated

    def counters(self, device, *, reset=False):
        if reset:
            self.peak, self.pool_peak = self.allocated, self.pool
        return self.allocated, self.peak, self.pool, self.pool_peak

    def spike(self, size, idle=0):
        self.peak = max(self.peak, self.allocated + size)
        self.pool = max(self.pool, self.allocated + size + idle)
        self.pool_peak = max(self.pool_peak, self.pool)


@pytest.fixture
def allocator(monkeypatch):
    allocator = Allocator()
    monkeypatch.setattr(workspace, "_counters", allocator.counters)
    return allocator


def test_prediction_prefers_measurement_then_scales_then_estimates():
    sizes = StageWorkspace()
    assert sizes.predict(LOW, 20) == (20, "estimated")
    sizes.record(LOW, 20, 10)
    assert sizes.predict(LOW, 20) == (10, "measured")
    assert sizes.predict(LOW, 22) == (11, "measured")
    assert sizes.predict(HIGH, 40) == (20, "scaled")
    assert sizes.predict((False, *HIGH[1:]), 40) == (40, "estimated")
    assert sizes.predict((True, "low", (1, 1, 50), 10), 10) == (10, "estimated")
    sizes.record(LOW, 20, 4)
    assert sizes.predict(LOW, 20) == (10, "measured")
    sizes.record(LOW, 20, 12)
    assert sizes.predict(LOW, 20) == (12, "measured")
    for index in range(100):
        sizes.record(index, 1, 1)
    assert len(sizes.records) == StageWorkspace.LIMIT


def test_peak_survives_external_reset_and_ignores_earlier_work(allocator):
    allocator.spike(50 * GIB)
    sizes = StageWorkspace()
    run = SamplingRun(sizes, 10)
    run.begin("cuda", LOW, 30 * GIB)
    allocator.spike(11 * GIB)
    run.sample()
    allocator.counters(None, reset=True)
    allocator.spike(GIB)
    run.sample()
    run.commit()
    assert sizes.records == {LOW: (30 * GIB, 11 * GIB)}


@pytest.mark.parametrize("before,idle,expected,reused", [
    (0, 0, 0, 0),  # the live tensors fill the pool
    (0, 4, 4, 0),  # the pool grew past them
    (20, 0, 0, 11),  # a large pool from earlier work did not grow
    (8, 4, 4, 8),  # partly reused, then grown
    (13, 4, 2, 11),  # earlier idle blocks are not a need
])
def test_pool_growth_counts_only_what_the_stage_added(allocator, before, idle, expected, reused):
    allocator.pool += before * GIB
    sizes = StageWorkspace()
    run = SamplingRun(sizes)
    run.begin("cuda", LOW, 30 * GIB)
    allocator.spike(11 * GIB, idle * GIB)
    run.sample()
    run.commit()
    assert sizes.records[LOW] == (30 * GIB, 11 * GIB)
    assert sizes.pool(LOW, 30 * GIB) == (expected * GIB, reused * GIB)
    # Another size inherits the scaled growth, but no reuse of idle blocks.
    assert sizes.pool(HIGH, 60 * GIB) == (2 * expected * GIB, 0)
    assert sizes.pool(HIGH, 29 * GIB) == (0, 0)
    sizes.clear()
    assert sizes.pool(LOW, 30 * GIB) == (0, 0)


@pytest.mark.parametrize("trim,free,trims", [(False, 1, 0), (True, 1, 1), (True, 9, 0)])
def test_tight_stage_returns_idle_pool_blocks(monkeypatch, allocator, trim, free, trims):
    calls = []
    monkeypatch.setattr(workspace.device_pressure, "snapshot", lambda device: dict(nvml_free=free, reusable=5))
    monkeypatch.setattr(management, "soft_empty_cache", lambda: calls.append(1))
    run = SamplingRun(StageWorkspace())
    run.begin("cuda", LOW, 30, trim=trim)
    run.sample()
    assert len(calls) == trims


class Base(torch.nn.Linear):
    def memory_required(self, shape, cond_shapes=None):
        return shape[0] * 14 * GIB

    def extra_conds_shapes(self, **_):
        return {}


@pytest.fixture
def h3():
    model = ModelPatcher(Base(2, 2), torch.device("cuda"), torch.device("cpu"))
    model.model_dtype = lambda: torch.bfloat16
    return model


def test_core_eviction_request_uses_the_known_workspace(monkeypatch, h3):
    """Core's own preparation must not evict for its doubled batch estimate."""
    sizes, shape, requests = StageWorkspace(), (1, 1, 100), []
    sizes.record((False, None, shape, None), 14 * GIB, 16 * GIB)
    monkeypatch.setattr(management, "load_models_gpu",
                        lambda models, memory_required, **_: requests.append(memory_required))
    monkeypatch.setattr(hybrid, "_reserve_prepared_sampling_memory", lambda *a, **k: None)
    prepare = hybrid.make_prepare_sampling_memory_wrapper(SimpleNamespace(retain_buffers=True, workspace=sizes))
    core = hybrid.comfy.sampler_helpers._prepare_sampling
    core(h3, shape, {})
    prepare(core, h3, shape, {}, {})
    assert requests == [28 * GIB, 16 * GIB]


def test_core_prepares_with_the_known_workspace(h3):
    sizes = StageWorkspace()
    state = SimpleNamespace(retain_buffers=True, workspace=sizes)
    shape, seen = (1, 1, 100), []

    def core(model, noise_shape, conds, **_):
        seen.append(hybrid.comfy.sampler_helpers.estimate_memory(model, noise_shape, conds)[0])
        raise RuntimeError("stop")

    prepare = hybrid.make_prepare_sampling_memory_wrapper(state)
    def call(**kwargs):
        with pytest.raises(RuntimeError, match="stop"):
            prepare(core, h3, shape, {}, {}, **kwargs)
    call()
    sizes.record((False, None, shape, None), 14 * GIB, 16 * GIB)
    call()
    sizes.record((False, None, shape, None), 14 * GIB, 60 * GIB)
    call()
    call(force_offload=True)
    assert seen == [28 * GIB, 16 * GIB, 28 * GIB, 28 * GIB]
    assert "memory_required" not in vars(h3.model)


@pytest.mark.parametrize("error", [RuntimeError("interrupted"), torch.cuda.OutOfMemoryError("full")])
def test_failed_stage_is_never_recorded(allocator, error):
    sizes = StageWorkspace()
    sizes.record(HIGH, 1, 1)
    run = SamplingRun(sizes, 10)
    run.begin("cuda", LOW, 30 * GIB)
    allocator.spike(GIB)
    run.sample()
    run.fail(error)
    run.commit()
    assert sizes.records == ({} if isinstance(error, torch.cuda.OutOfMemoryError) else {HIGH: (1, 1)})


def test_missing_counters_keep_the_estimate(monkeypatch):
    monkeypatch.setattr(workspace, "_counters", lambda *a, **k: None)
    sizes = StageWorkspace()
    run = SamplingRun(sizes)
    run.begin("cuda", LOW, 30)
    run.sample()
    run.commit()
    assert not sizes.records


def test_second_run_is_admitted_with_the_measured_size(monkeypatch, allocator, h3):
    """Estimate first, measurement next. Only the device target includes the pool growth."""
    model = h3
    estimate, history, reserve = 14 * GIB, 8 * GIB, GIB // 2
    monkeypatch.setattr(hybrid, "_cuda_allocator_snapshot", lambda device=None: None)
    monkeypatch.setattr(hybrid, "_history_bytes", lambda *_: history)
    monkeypatch.setattr(management, "current_loaded_models", [])
    monkeypatch.setattr(management, "minimum_inference_memory", lambda: GIB)
    monkeypatch.setattr(management, "extra_reserved_memory", lambda: reserve)
    monkeypatch.setattr(management, "get_free_memory", lambda device: free[0])
    monkeypatch.setattr(management, "free_memory", lambda *a, **k: pytest.fail("Core eviction"))
    monkeypatch.setattr(hybrid.comfy.sampler_helpers, "estimate_memory", lambda *_: (2 * estimate, estimate))
    monkeypatch.setattr(hybrid.comfy.sampler_helpers, "get_additional_models", lambda *_: ([], 0))
    targets, free = [], [2 * estimate + reserve]
    monkeypatch.setattr(hybrid.device_pressure, "protect_workspace",
                        lambda device, keep, target, *_, pool_credit: targets.append((target, pool_credit)) or {})
    state = SimpleNamespace(retain_buffers=True, workspace=StageWorkspace())
    prepare = hybrid.make_prepare_sampling_memory_wrapper(state)
    outer = hybrid.make_outer_release_wrapper(state)

    def sample(noise, latent, sampler, sigmas):
        assert active_run.get().steps == 10
        prepare(lambda *a, **k: (model.model, {}, []), model, (1, 1, 100), {}, {})
        allocator.spike(11 * GIB, 3 * GIB)
        active_run.get().sample()

    for _ in range(2):
        outer(sample, None, None, None, torch.linspace(1, 0, 11))
        free[0] = 11 * GIB + reserve
    assert active_run.get() is None
    assert targets == [(estimate + history + reserve, 0), (14 * GIB + reserve, 0)]


def test_history_counts_only_fillable_slots():
    net = SimpleNamespace(patch_size=(1, 2, 2), latents_dim=24, audio_latents_dim=32, hidden_size=8)
    model = SimpleNamespace(model=SimpleNamespace(diffusion_model=net), model_dtype=lambda: torch.bfloat16)
    config = SimpleNamespace(enabled=True, max_history=8, history_storage="vram")
    options = {"spectrum_h3_binding": SimpleNamespace(runtime=SimpleNamespace(config=config))}
    full = hybrid._history_bytes(model, (1, 1, 960), options, "high")
    token = active_run.set(SamplingRun(StageWorkspace(), 6))
    try:
        assert hybrid._history_bytes(model, (1, 1, 960), options, "high") == full * 6 // 8
    finally:
        active_run.reset(token)
