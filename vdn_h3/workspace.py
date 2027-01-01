"""Measured GPU workspace of completed VDN sampling stages."""
from __future__ import annotations

import contextvars
from dataclasses import dataclass

import comfy.model_management as mm
import torch

from . import device_pressure

active_run = contextvars.ContextVar("vdn_sampling_run", default=None)


def _counters(device, *, reset=False):
    """Return current and peak allocator bytes, or None when they are unavailable."""
    try:
        if not torch.cuda.is_available():
            return None
        if reset:
            torch.cuda.reset_peak_memory_stats(device)
        stats = torch.cuda.memory_stats(device)
        return stats["allocated_bytes.all.current"], stats["allocated_bytes.all.peak"]
    except (RuntimeError, KeyError, AssertionError):
        return None


@dataclass
class _Stage:
    device: object
    key: tuple
    basis: int
    allocated: int
    trim: bool
    peak: int = 0


class SamplingRun:
    """One outer sampler call. Reads peaks between admission and completion."""

    def __init__(self, workspace, steps=None):
        self.workspace = workspace
        self.steps = steps
        self.stage = None

    def begin(self, device, key, basis, *, trim=False):
        self.commit()
        counters = _counters(device, reset=True)
        if counters is not None:
            self.stage = _Stage(device, key, basis, counters[0], trim)

    def sample(self):
        """Keep the highest peak. Other tools can reset the allocator's own peak."""
        stage = self.stage
        if stage is None:
            return
        counters = _counters(stage.device)
        if counters is None:
            self.stage = None
            return
        stage.peak = max(stage.peak, counters[1])
        if stage.trim:
            # The admission counted on idle pool blocks. Return them when the
            # device has less free memory than the pool holds idle.
            current = device_pressure.snapshot(stage.device)
            if current is not None and current["nvml_free"] < current["reusable"]:
                mm.soft_empty_cache()

    def commit(self):
        stage, self.stage = self.stage, None
        # Count live tensors only. Pool growth also contains idle blocks that the
        # allocator keeps while the device has room.
        if stage is not None and stage.peak > stage.allocated:
            self.workspace.record(stage.key, stage.basis, stage.peak - stage.allocated)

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
        # A stage that starts with warm scratch shows less growth.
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
