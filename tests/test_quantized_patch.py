from __future__ import annotations

import pytest
import torch
from torch import nn
import torch.nn.functional as F

import comfy.model_management
import comfy.model_patcher

from vdn_h3 import apply
from vdn_h3.apply import apply_adapters


class QuantizedLikeLinear(nn.Module):
    """Synthetic custom-weight module for merge and non-mutating runtime-bypass lifecycles.

    ``convert_weight`` / ``set_weight`` stand in for dequantize/requantize in the
    eager merge path. ``weight_function`` remains present specifically so the
    bypass regression can assert that the runtime path installs neither a weight wrapper nor a forward replacement
    or forces this custom-weight module onto that path.
    """

    def __init__(self, dim=8):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(dim, dim), requires_grad=False)
        self.bias = None
        self.convert_calls = 0
        self.set_calls = 0
        self.comfy_cast_weights = False
        self.weight_function = []
        self.bias_function = []

    def convert_weight(self, weight, inplace=False, **kwargs):
        self.convert_calls += 1
        return weight.float()

    def set_weight(self, weight, inplace_update=False, seed=None,
                   return_weight=False, **kwargs):
        self.set_calls += 1
        if return_weight:
            return weight
        self.weight = nn.Parameter(weight.detach().clone(), requires_grad=False)
        return self.weight

    def forward(self, x):
        weight = self.weight
        for function in self.weight_function:
            weight = function(weight)
        return F.linear(x, weight)


class QuantizedLikeDiffusion(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc2 = QuantizedLikeLinear()
        self.use_adaln_curves = False


class ToyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.diffusion_model = QuantizedLikeDiffusion()
        self.device = torch.device("cpu")


def _patcher():
    model = ToyModel()
    return model, comfy.model_patcher.ModelPatcher(
        model, torch.device("cpu"), torch.device("cpu"))


def test_native_adapter_uses_custom_weight_convert_and_set_contract():
    torch.manual_seed(71)
    model, patcher = _patcher()
    module = model.diffusion_model.fc2
    base_weight = module.weight.detach().clone()
    base_forward = module.forward.__func__

    a = torch.randn(3, 8)
    b = torch.randn(8, 3)
    converted = {"default": {"fc2": (a, b, 1.0)}}
    report = apply_adapters(
        patcher, converted, 1.0, mode="merge", stage_path=None)
    assert report["default"]["native_weight_patches"] == 1
    assert module.forward.__func__ is base_forward

    patcher.patch_model(device_to=torch.device("cpu"))
    assert module.convert_calls >= 1
    assert module.set_calls >= 1
    assert module.forward.__func__ is base_forward
    expected = base_weight.float() + b.float() @ a.float()
    assert torch.allclose(module.weight.float(), expected, atol=2e-6, rtol=2e-6)

    x = torch.randn(4, 8)
    got = module(x)
    assert torch.allclose(got, F.linear(x, expected), atol=2e-6, rtol=2e-6)

    patcher.unpatch_model(device_to=torch.device("cpu"))
    assert module.forward.__func__ is base_forward
    assert torch.equal(module.weight, base_weight)


def test_custom_weight_patch_repeated_clone_cycles_do_not_accumulate():
    torch.manual_seed(72)
    model, patcher = _patcher()
    module = model.diffusion_model.fc2
    base_weight = module.weight.detach().clone()

    a = torch.randn(2, 8)
    b = torch.randn(8, 2)
    apply_adapters(
        patcher, {"default": {"fc2": (a, b, 1.0)}},
        1.0, mode="merge", stage_path=None)
    expected = base_weight.float() + b.float() @ a.float()

    for cycle in range(6):
        clone = patcher.clone()
        clone.patch_model(device_to=torch.device("cpu"))
        assert torch.allclose(
            module.weight.float(), expected, atol=2e-6, rtol=2e-6), cycle
        clone.unpatch_model(device_to=torch.device("cpu"))
        assert torch.equal(module.weight, base_weight), cycle


def test_bypass_custom_weight_preserves_native_weight_path():
    torch.manual_seed(73)
    model, patcher = _patcher()
    module = model.diffusion_model.fc2
    base_weight = module.weight.detach().clone()
    true_forward = module.forward
    a = torch.randn(3, 8)
    b = torch.randn(8, 3)

    report = apply_adapters(
        patcher, {"default": {"fc2": (a, b, 1.0)}},
        1.0, mode="bypass", stage_path=None)
    assert report["default"]["native_weight_patches"] == 0
    assert report["default"]["runtime_bypass_targets"] == 1
    assert not patcher.patches
    assert "vdn_lora" in patcher.injections
    assert not patcher.weight_wrapper_patches
    assert module.forward == true_forward

    patcher.patch_model(device_to=torch.device("cpu"))
    try:
        # The hotfix must not materialize/requantize a patched base parameter and
        # must not install a weight_function on the custom/quantized base layer.
        assert module.convert_calls == 0
        assert module.set_calls == 0
        assert torch.equal(module.weight, base_weight)
        assert len(module.weight_function) == 0
        assert module.forward == true_forward

        x = torch.randn(4, 8)
        expected = F.linear(x, base_weight) + F.linear(F.linear(x, a), b)
        got = module(x)
        assert torch.allclose(got, expected, atol=2e-6, rtol=2e-6)
        assert torch.equal(module.weight, base_weight)
    finally:
        patcher.unpatch_model(device_to=torch.device("cpu"))

    assert torch.equal(module.weight, base_weight)
    assert len(module.weight_function) == 0
    assert module.forward == true_forward


def test_bypass_repeated_custom_weight_clone_cycles_do_not_accumulate():
    torch.manual_seed(74)
    model, patcher = _patcher()
    module = model.diffusion_model.fc2
    base_weight = module.weight.detach().clone()
    true_forward = module.forward
    a = torch.randn(2, 8)
    b = torch.randn(8, 2)
    x = torch.randn(3, 8)
    expected = F.linear(x, base_weight) + F.linear(F.linear(x, a), b)

    apply_adapters(
        patcher, {"default": {"fc2": (a, b, 1.0)}},
        1.0, mode="bypass", stage_path=None)

    for cycle in range(8):
        clone = patcher.clone()
        clone.patch_model(device_to=torch.device("cpu"))
        try:
            assert len(module.weight_function) == 0, cycle
            assert module.forward == true_forward, cycle
            assert torch.allclose(module(x), expected, atol=2e-6, rtol=2e-6), cycle
            assert torch.equal(module.weight, base_weight), cycle
        finally:
            clone.unpatch_model(device_to=torch.device("cpu"))
        assert module.forward == true_forward, cycle
        assert torch.equal(module.weight, base_weight), cycle


class CudaLike(torch.Tensor):
    """A host tensor that reports a CUDA device until it is copied to the host."""

    @property
    def device(self):
        return torch.device("cuda", 0)

    def to(self, *args, **kwargs):
        return self.as_subclass(torch.Tensor).clone()


@pytest.mark.parametrize("host_ratio,moved", [(4, True), (1, False)])
def test_fused_originals_do_not_stay_on_the_device(monkeypatch, host_ratio, moved):
    model, patcher = _patcher()
    module = model.diffusion_model.fc2
    original = module.weight.detach().clone()
    monkeypatch.setattr(apply, "_int8_fused_fc2", lambda dm, modules: list(modules))
    monkeypatch.setattr(comfy.model_management, "get_free_memory", lambda device: host_ratio * original.nbytes)
    converted = {"default": {"fc2": (torch.randn(3, 8), torch.randn(8, 3), 1.0)}}
    report = apply_adapters(patcher, converted, 1.0, mode="bypass", stage_path=None)
    assert report["default"]["fused_native_targets"] == 1

    key = "diffusion_model.fc2.weight"
    clone = patcher.clone()
    clone.add_patches({"diffusion_model.other": (torch.zeros(1),)})
    patch = clone.patch_weight_to_device

    def patch_on_device(name, *args, **kwargs):
        patch(name, *args, **kwargs)
        saved = clone.backup[name]
        clone.backup[name] = saved._replace(weight=saved.weight.detach().as_subclass(CudaLike))

    monkeypatch.setattr(clone, "patch_weight_to_device", patch_on_device)
    clone.patch_model(device_to=torch.device("cpu"))
    assert not torch.equal(module.weight, original)
    assert (type(clone.backup[key].weight) is CudaLike) is not moved
    clone.unpatch_model(torch.device("cpu"))
    torch.testing.assert_close(module.weight.detach().as_subclass(torch.Tensor), original, rtol=0, atol=0)
