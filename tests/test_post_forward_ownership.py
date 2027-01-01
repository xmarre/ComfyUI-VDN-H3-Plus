"""Large residuals must preserve tensors retained by other providers."""
import logging
import importlib.util
from types import SimpleNamespace

import pytest
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.modules.module import register_module_forward_hook
from torch.utils._python_dispatch import TorchDispatchMode

import comfy.model_management
import comfy.ops
from comfy.weight_adapter import LoKrAdapter, LoRAAdapter
from comfy.weight_adapter.bypass import BypassForwardHook

from vdn_h3 import apply


def setup(monkeypatch, module=None):
    monkeypatch.setattr(apply, "_POST_FORWARD_DELTA_TILE_BYTES", 64)
    module = nn.Linear(4, 6) if module is None else module
    plan = apply._PostForwardLoRA(((torch.randn(2, 4), torch.randn(6, 2), 0.5),))
    x = torch.randn(2, 19, 4)
    return module, plan, x


@pytest.mark.parametrize("provider", ["dispatch", "function", "factory", "contracts"])
@pytest.mark.parametrize("failure", ["missing", "raises"])
def test_unavailable_ownership_apis_preserve_functional_result(monkeypatch, provider, failure):
    module, plan, x = setup(monkeypatch)
    with torch.no_grad():
        base = module(x)
        down, up, _ = plan._weights_for(x)
        expected = base + F.linear(F.linear(x, down), up)
    owner, name = {
        "dispatch": (torch.utils._python_dispatch, "_get_current_dispatch_mode"),
        "function": (torch.overrides, "_get_current_function_mode"),
        "factory": (comfy.ops, "mixed_precision_ops"),
        "contracts": (apply, "_linear_forward_contracts"),
    }[provider]

    def unavailable(*args, **kwargs):
        raise RuntimeError("optional API unavailable")

    apply._linear_forward_contracts.cache_clear()
    if failure == "missing":
        monkeypatch.delattr(owner, name)
    else:
        monkeypatch.setattr(owner, name, unavailable)
    handle = module.register_forward_hook(plan)
    try:
        with torch.no_grad():
            actual = module(x)
        torch.testing.assert_close(actual, expected)
        # A missing optional mixed-precision factory cannot invalidate the
        # independently qualified stock torch Linear implementation.
        assert plan._bounded_reported == (provider == "factory" and failure == "missing")
    finally:
        handle.remove()
        monkeypatch.undo()
        apply._linear_forward_contracts.cache_clear()


def test_import_without_private_dispatch_getter(monkeypatch):
    monkeypatch.delattr(torch.utils._python_dispatch, "_get_current_dispatch_mode")
    spec = importlib.util.spec_from_file_location("vdn_apply_optional_api_test", apply.__file__)
    loaded = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(loaded)
    assert not loaded._owns_post_forward_output(nn.Linear(4, 6), object())


@pytest.mark.parametrize("kind", ["earlier", "later", "kwargs", "global"])
def test_competing_hooks_preserve_captured_activation(monkeypatch, kind):
    module, plan, x = setup(monkeypatch)
    captured = []
    handles = []
    with torch.no_grad():
        base = module(x)
        down, up, _ = plan._weights_for(x)
        expected = base + F.linear(F.linear(x, down), up)

    def capture(_module, _inputs, output):
        captured.append((output, output.clone()))

    if kind == "later":
        handles.append(module.register_forward_hook(plan))
    if kind == "global":
        handles.append(register_module_forward_hook(capture))
    elif kind == "kwargs":
        handles.append(module.register_forward_hook(
            lambda m, args, kwargs, out: capture(m, args, out), with_kwargs=True))
    else:
        handles.append(module.register_forward_hook(capture))
    if kind != "later":
        handles.append(module.register_forward_hook(plan))
    try:
        with torch.no_grad():
            actual = module(x)
        torch.testing.assert_close(actual, expected)
        assert captured
        for tensor, snapshot in captured:
            assert torch.equal(tensor, snapshot)
        assert not plan._bounded_reported
    finally:
        for handle in reversed(handles):
            handle.remove()


@pytest.mark.parametrize("kind", ["instance", "class", "cast"])
def test_caching_forward_wrapper_preserves_its_output(monkeypatch, kind):
    saved = []

    class CachingLinear(nn.Linear):
        def forward(self, x):
            output = super().forward(x)
            saved.append((output, output.clone()))
            return output

    module = CachingLinear(4, 6) if kind == "class" else nn.Linear(4, 6)
    if kind == "cast":
        module = comfy.ops.manual_cast.Linear(4, 6)
        with torch.no_grad():
            module.weight.normal_()
            module.bias.zero_()
    module, plan, x = setup(monkeypatch, module)
    handle = module.register_forward_hook(plan)
    # Install after VDN so a qualification cached at injection would be stale.
    if kind in ("instance", "cast"):
        name = "forward" if kind == "instance" else "forward_comfy_cast_weights"
        original = getattr(module, name)

        def wrapped(x):
            output = original(x)
            saved.append((output, output.clone()))
            return output

        setattr(module, name, wrapped)
    try:
        with torch.no_grad():
            actual = module(x)
        assert saved
        for tensor, snapshot in saved:
            assert torch.equal(tensor, snapshot)
            assert actual.data_ptr() != tensor.data_ptr()
        assert not plan._bounded_reported
    finally:
        handle.remove()


@pytest.mark.parametrize("provider", ["torch", "manual", "mixed"])
def test_unwrapped_linear_contract_enables_bounded_path(monkeypatch, provider):
    cls = {"torch": nn.Linear, "manual": comfy.ops.manual_cast.Linear,
           "mixed": comfy.ops.mixed_precision_ops(compute_dtype=torch.float32).Linear}[provider]
    module = cls(4, 6)
    module.weight = nn.Parameter(torch.randn(6, 4), requires_grad=False)
    module.bias = nn.Parameter(torch.randn(6), requires_grad=False)
    module, plan, x = setup(monkeypatch, module)
    with torch.no_grad():
        base = module(x)
        down, up, _ = plan._weights_for(x)
        expected = base + F.linear(F.linear(x, down), up)
    handle = module.register_forward_hook(plan)
    try:
        with torch.no_grad():
            actual = module(x)
        torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)
        assert plan._bounded_reported
        # A subsequently added observer must disable mutation on the next call.
        captured = []
        observer = module.register_forward_hook(
            lambda m, args, out: captured.append((out, out.clone())), prepend=True)
        try:
            with torch.no_grad():
                module(x)
            assert torch.equal(*captured[0])
            assert plan._bounded_fallback_reported
        finally:
            observer.remove()
    finally:
        handle.remove()


def test_fatal_oom_diagnostics_preserve_original_error(monkeypatch):
    module, plan, x = setup(monkeypatch)
    output = module(x)
    error = torch.OutOfMemoryError("original allocation failure")
    calls = []

    def fail(*args):
        raise error

    monkeypatch.setattr(plan, "_apply", fail)
    monkeypatch.setattr(apply, "_log_post_forward_oom", lambda *args: calls.append(args))
    for _ in range(2):
        with pytest.raises(torch.OutOfMemoryError) as caught:
            plan(module, (x,), output)
        assert caught.value is error
    assert len(calls) == 1


def test_allocator_diagnostics_report_backend_and_stats(monkeypatch, caplog):
    monkeypatch.setattr(torch.cuda, "get_allocator_backend", lambda: "cudaMallocAsync")
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (123, 456))
    monkeypatch.setattr(torch.cuda, "memory_stats", lambda device: {"allocated_bytes.all.current": 42})
    monkeypatch.setattr(torch.cuda, "memory_summary", lambda device: "allocator summary")
    with caplog.at_level(logging.WARNING, logger="comfy.vdn"):
        apply._log_post_forward_oom(SimpleNamespace(device=torch.device("cuda:0")), torch.empty(2, 6))
    assert "cudaMallocAsync" in caplog.text
    assert "allocated_bytes.all.current" in caplog.text
    assert "allocator summary" in caplog.text


def test_unavailable_summary_keeps_other_allocator_evidence(monkeypatch, caplog):
    monkeypatch.setattr(torch.cuda, "get_allocator_backend", lambda: "cudaMallocAsync")
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (123, 456))
    monkeypatch.setattr(torch.cuda, "memory_stats", lambda device: {"active_bytes.all.current": 42})

    def unavailable(device):
        raise KeyError("unsupported counter")

    monkeypatch.setattr(torch.cuda, "memory_summary", unavailable)
    with caplog.at_level(logging.WARNING, logger="comfy.vdn"):
        apply._log_post_forward_oom(SimpleNamespace(device=torch.device("cuda:0")), torch.empty(2, 6))
    assert "cudaMallocAsync" in caplog.text
    assert "active_bytes.all.current" in caplog.text
    assert "unavailable" in caplog.text


def test_missing_allocator_api_keeps_other_oom_evidence(monkeypatch, caplog):
    monkeypatch.delattr(torch.cuda, "get_allocator_backend")
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (123, 456))
    monkeypatch.setattr(torch.cuda, "memory_stats", lambda device: {})
    monkeypatch.setattr(torch.cuda, "memory_summary", lambda device: "allocator summary")
    with caplog.at_level(logging.WARNING, logger="comfy.vdn"):
        apply._log_post_forward_oom(SimpleNamespace(device=torch.device("cuda:0")), torch.empty(2, 6))
    assert "unavailable" in caplog.text
    assert "allocator summary" in caplog.text


def test_up_projection_oom_after_committed_tile_does_not_double_apply(monkeypatch):
    module, plan, x = setup(monkeypatch)
    with torch.no_grad():
        expected = module(x)
        down, up, _ = plan._weights_for(x)
        expected = expected + F.linear(F.linear(x, down), up)
    linear = F.linear
    up_calls = []

    def pressured(inputs, weight, bias=None):
        if weight is up:
            up_calls.append(inputs.shape[-2])
            if len(up_calls) == 2:
                raise torch.OutOfMemoryError("up projection allocation failed")
        return linear(inputs, weight, bias)

    # Two rows per initial tile; fail on the second tile's up projection.
    monkeypatch.setattr(apply, "_POST_FORWARD_DELTA_TILE_BYTES", 96)
    monkeypatch.setattr(apply, "_POST_FORWARD_DIRECT_GEMM", False)
    monkeypatch.setattr(apply.F, "linear", pressured)
    handle = module.register_forward_hook(plan)
    try:
        with torch.no_grad():
            actual = module(x)
        torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)
        assert up_calls[:3] == [2, 2, 1]
        assert not plan._oom_reported
    finally:
        handle.remove()


def test_dispatch_observer_preserves_base_projection(monkeypatch):
    module, plan, x = setup(monkeypatch)
    captured = []

    class Capture(TorchDispatchMode):
        def __torch_dispatch__(self, operation, types, args=(), kwargs=None):
            result = operation(*args, **(kwargs or {}))
            # Retain the base GEMM result, before VDN computes its owned delta.
            if not captured and isinstance(result, torch.Tensor) and result.numel() == 2 * 19 * 6:
                captured.append((result, result.clone()))
            return result

    handle = module.register_forward_hook(plan)
    try:
        with torch.no_grad(), Capture():
            module(x)
        assert captured
        for tensor, snapshot in captured:
            assert torch.equal(tensor, snapshot)
        assert not plan._bounded_reported
    finally:
        handle.remove()


def test_custom_module_dispatch_does_not_qualify(monkeypatch):
    class CustomCall(nn.Linear):
        def __call__(self, *args, **kwargs):
            return super().__call__(*args, **kwargs)

    module, plan, x = setup(monkeypatch, CustomCall(4, 6))
    handle = module.register_forward_hook(plan)
    try:
        with torch.no_grad():
            module(x)
        assert not plan._bounded_reported
    finally:
        handle.remove()


def bypass(monkeypatch, module, adapter, strength):
    monkeypatch.setattr(comfy.model_management, "get_torch_device", lambda: torch.device("cpu"))
    hook = BypassForwardHook(module, adapter, multiplier=strength)
    hook.inject()
    return hook


def lora(cls=LoRAAdapter):
    return cls(set(), (torch.randn(6, 2), torch.randn(2, 4), 1.0, None, None, None))


def lokr():
    return LoKrAdapter(set(), (torch.randn(2, 2), torch.randn(3, 2), None, None, None, None, None, None, None))


def linear(provider):
    cls = {"torch": nn.Linear, "manual": comfy.ops.manual_cast.Linear,
           "mixed": comfy.ops.mixed_precision_ops(compute_dtype=torch.float32).Linear}[provider]
    module = cls(4, 6)
    module.weight = nn.Parameter(torch.randn(6, 4), requires_grad=False)
    module.bias = nn.Parameter(torch.randn(6), requires_grad=False)
    return module


@pytest.mark.parametrize("provider", ["torch", "manual", "mixed"])
@pytest.mark.parametrize("adapters", [[lora], [lokr], [lora, lora], [lora, lokr, lora]])
@pytest.mark.parametrize("mode", [torch.no_grad, torch.inference_mode])
def test_runtime_bypass_adapters_keep_output_ownership(monkeypatch, provider, adapters, mode):
    module, plan, x = setup(monkeypatch, linear(provider))
    hooks = [bypass(monkeypatch, module, make(), 0.5 + i) for i, make in enumerate(adapters)]
    source = x.clone()
    with mode():
        base = module(x).clone()
        down, up, _ = plan._weights_for(x)
        expected = base + F.linear(F.linear(x, down), up)
        handle = module.register_forward_hook(plan)
        actual = module(x)
        assert plan._bounded_reported and not plan._bounded_fallback_reported
        torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)
        # A second call starts from an unmodified base result.
        torch.testing.assert_close(module(x), expected, rtol=1e-5, atol=1e-5)
        assert torch.equal(x, source)
        handle.remove()
        for hook in reversed(hooks):
            hook.eject()
        assert apply._module_forward(module).__func__ is type(module).forward


def retaining_g(saved):
    def g(y):
        saved.append((y, y.clone()))
        return y
    return g


@pytest.mark.parametrize("kind", ["g", "class_g", "class_bypass", "bypass_forward", "wrapped_below", "wrapped_above",
                                  "hook_subclass", "patched_hook", "caching_class", "cast"])
def test_bypass_chain_with_an_observer_preserves_its_tensor(monkeypatch, kind):
    saved = []

    def caching(original):
        def forward(*args, **kwargs):
            out = original(*args, **kwargs)
            saved.append((out, out.clone()))
            return out
        return forward

    class Caching(nn.Linear):
        def forward(self, x):
            return caching(super().forward)(x)

    class RetainingAdapter(LoRAAdapter):
        def g(self, y):
            return retaining_g(saved)(y)

    class RetainingHook(BypassForwardHook):
        def _bypass_forward(self, x):
            return caching(super()._bypass_forward)(x)

    module = {"caching_class": Caching(4, 6), "cast": linear("manual")}.get(kind) or nn.Linear(4, 6)
    module, plan, x = setup(monkeypatch, module)
    adapter = lora(RetainingAdapter if kind == "class_g" else LoRAAdapter)
    if kind == "g":
        adapter.g = retaining_g(saved)
    if kind == "bypass_forward":
        adapter.bypass_forward = lambda forward, x: caching(forward)(x)
    if kind in ("bypass_forward", "class_bypass"):
        monkeypatch.setattr(LoRAAdapter, "bypass_forward", lambda self, forward, x: caching(forward)(x))
    if kind == "cast":
        module.forward_comfy_cast_weights = caching(module.forward_comfy_cast_weights)
    if kind == "wrapped_below":
        module.forward = caching(module.forward)
    if kind == "patched_hook":
        monkeypatch.setattr(BypassForwardHook, "_bypass_forward",
                            lambda self, x, original=BypassForwardHook._bypass_forward: caching(original)(self, x))
    if kind == "hook_subclass":
        monkeypatch.setattr(comfy.model_management, "get_torch_device", lambda: torch.device("cpu"))
        RetainingHook(module, adapter, multiplier=0.5).inject()
    else:
        bypass(monkeypatch, module, adapter, 0.5)
    if kind == "wrapped_above":
        module.forward = caching(module.forward)
    with torch.no_grad():
        base = module(x).clone()
        saved.clear()
        down, up, _ = plan._weights_for(x)
        expected = base + F.linear(F.linear(x, down), up)
        module.register_forward_hook(plan)
        torch.testing.assert_close(module(x), expected, rtol=1e-5, atol=1e-5)
    assert saved and all(torch.equal(tensor, snapshot) for tensor, snapshot in saved)
    assert plan._bounded_fallback_reported and not plan._bounded_reported


@pytest.mark.parametrize("wrapped", [False, True])
def test_missing_bypass_api_only_affects_replaced_forwards(monkeypatch, wrapped):
    module, plan, x = setup(monkeypatch)
    if wrapped:
        bypass(monkeypatch, module, lora(), 0.5)
    module.register_forward_hook(plan)
    monkeypatch.delattr(comfy.weight_adapter.bypass, "BypassForwardHook")
    with torch.no_grad():
        if wrapped:
            # The hook's own code is unaffected, only its qualification is.
            assert not apply._owns_post_forward_output(module, plan)
        else:
            module(x)
            assert plan._bounded_reported and not plan._bounded_fallback_reported
