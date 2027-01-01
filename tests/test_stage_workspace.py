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
    def __init__(self, allocated=20 * GIB, reserved=22 * GIB):
        self.allocated = self.allocated_peak = allocated
        self.reserved = self.reserved_peak = reserved

    def counters(self, device, *, reset=False):
        if reset:
            self.allocated_peak, self.reserved_peak = self.allocated, self.reserved
        return self.allocated, self.allocated_peak, self.reserved, self.reserved_peak

    def spike(self, size):
        self.allocated_peak = max(self.allocated_peak, self.allocated + size)
        self.reserved = max(self.reserved, self.allocated + size)
        self.reserved_peak = max(self.reserved_peak, self.reserved)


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
    allocator.reserved = 22 * GIB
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


def test_warm_pool_uses_live_tensor_peak(allocator):
    allocator.reserved = 40 * GIB
    sizes = StageWorkspace()
    run = SamplingRun(sizes)
    run.begin("cuda", LOW, 30 * GIB)
    allocator.allocated_peak = 29 * GIB
    run.sample()
    run.commit()
    assert sizes.records[LOW][1] == 9 * GIB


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


def test_second_run_is_admitted_with_the_measured_size(monkeypatch, allocator):
    """Estimate first, measurement next. Neither target has a fixed allowance."""
    model = ModelPatcher(torch.nn.Linear(2, 2), torch.device("cuda"), torch.device("cpu"))
    model.model_dtype = lambda: torch.bfloat16
    estimate, history, reserve = 14 * GIB, 8 * GIB, GIB // 2
    monkeypatch.setattr(hybrid, "_cuda_allocator_snapshot", lambda device=None: None)
    monkeypatch.setattr(hybrid, "_history_bytes", lambda *_: history)
    monkeypatch.setattr(management, "current_loaded_models", [])
    monkeypatch.setattr(management, "minimum_inference_memory", lambda: GIB)
    monkeypatch.setattr(management, "extra_reserved_memory", lambda: reserve)
    monkeypatch.setattr(management, "get_free_memory", lambda device: estimate + reserve)
    monkeypatch.setattr(management, "free_memory", lambda *a, **k: pytest.fail("Core eviction"))
    monkeypatch.setattr(hybrid.comfy.sampler_helpers, "estimate_memory", lambda *_: (estimate, 0))
    monkeypatch.setattr(hybrid.comfy.sampler_helpers, "get_additional_models", lambda *_: ([], 0))
    targets = []
    monkeypatch.setattr(hybrid.device_pressure, "protect_workspace",
                        lambda device, keep, target, *_: targets.append(target) or {})
    state = SimpleNamespace(retain_buffers=True, workspace=StageWorkspace())
    prepare = hybrid.make_prepare_sampling_memory_wrapper(state)
    outer = hybrid.make_outer_release_wrapper(state)

    def sample(noise, latent, sampler, sigmas):
        assert active_run.get().steps == 10
        prepare(lambda *a, **k: (model.model, {}, []), model, (1, 1, 100), {}, {})
        allocator.spike(11 * GIB)
        active_run.get().sample()

    for _ in range(2):
        outer(sample, None, None, None, torch.linspace(1, 0, 11))
    assert active_run.get() is None
    assert targets == [estimate + history + reserve, 11 * GIB + reserve]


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
