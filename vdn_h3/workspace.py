"""Measured GPU workspace of completed VDN sampling stages."""
from __future__ import annotations

import contextvars
from dataclasses import dataclass

import torch

active_run = contextvars.ContextVar("vdn_sampling_run", default=None)


def _counters(device, *, reset=False):
    """Return current and peak allocator bytes, or None when they are unavailable."""
    try:
        if not torch.cuda.is_available():
            return None
        if reset:
            torch.cuda.reset_peak_memory_stats(device)
        stats = torch.cuda.memory_stats(device)
        return tuple(stats[f"{name}_bytes.all.{kind}"]
                     for name in ("allocated", "reserved") for kind in ("current", "peak"))
    except (RuntimeError, KeyError, AssertionError):
        return None


@dataclass
class _Stage:
    device: object
    key: tuple
    basis: int
    allocated: int
    reserved: int
    allocated_peak: int = 0
    reserved_peak: int = 0


class SamplingRun:
    """One outer sampler call. Reads peaks between admission and completion."""

    def __init__(self, workspace, steps=None):
        self.workspace = workspace
        self.steps = steps
        self.stage = None

    def begin(self, device, key, basis):
        self.commit()
        counters = _counters(device, reset=True)
        if counters is not None:
            allocated, _, reserved, _ = counters
            self.stage = _Stage(device, key, basis, allocated, reserved)

    def sample(self):
        """Keep the highest peak. Other tools can reset the allocator's own peak."""
        stage = self.stage
        if stage is None:
            return
        counters = _counters(stage.device)
        if counters is None:
            self.stage = None
            return
        stage.allocated_peak = max(stage.allocated_peak, counters[1])
        stage.reserved_peak = max(stage.reserved_peak, counters[3])

    def commit(self):
        stage, self.stage = self.stage, None
        if stage is None or not stage.allocated_peak:
            return
        # Pool growth shows that idle blocks could not serve the stage, so it
        # includes fragmentation. Without growth only live tensors are known.
        peak = stage.reserved_peak if stage.reserved_peak > stage.reserved else stage.allocated_peak
        if peak > stage.allocated:
            self.workspace.record(stage.key, stage.basis, peak - stage.allocated)

    def fail(self, error):
        self.stage = None
        if isinstance(error, torch.cuda.OutOfMemoryError):
            # Do not admit the next attempt with the sizes that just failed.
            self.workspace.clear()


class StageWorkspace:
    """Predict a stage's workspace from completed stages of the same model."""

    LIMIT = 32

    def __init__(self):
        self.records = {}

    def clear(self):
        self.records.clear()

    def record(self, key, basis, used):
        known = self.records.pop(key, None)
        # A stage that starts with warm scratch or a warm pool shows less growth.
        if known is not None and known[1] * basis > used * known[0]:
            basis, used = known
        self.records[key] = (basis, used)
        while len(self.records) > self.LIMIT:
            self.records.pop(next(iter(self.records)))

    def predict(self, key, basis):
        """Return bytes and their source. ``basis`` is the estimate for this stage.

        ``key`` starts with a flag for device history, because stages with and
        without history do not scale alike.
        """
        known = self.records.get(key)
        if known is not None:
            # References and text change the sequence length without changing the key.
            return max(known[1], known[1] * basis // known[0]), "measured"
        for other, (size, used) in reversed(self.records.items()):
            # Fixed costs make this an overestimate for larger stages only.
            if other[0] == key[0] and size <= basis:
                return used * basis // size, "scaled"
        return basis, "estimated"
