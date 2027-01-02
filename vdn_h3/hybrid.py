"""VDN-H3 hybrid-attention integration for ComfyUI MiniMax-H3."""
from __future__ import annotations

import collections
import contextvars
import copy
import logging
import math
import time
import uuid
from contextlib import contextmanager, nullcontext
from time import monotonic

import torch
import torch.nn.functional as F

import comfy.ldm.common_dit
import comfy.ldm.minimax.model as minimax_model
import comfy.model_management
import comfy.quant_ops
import comfy.sampler_helpers
from comfy.ldm.modules.attention import AttentionTensorContainer, optimized_attention
from comfy.patcher_extension import WrappersMP

from vdn_h3.query_positions import native_plan_summary
from vdn_h3.softmax_provider import KEY_V4, PREPROCESS_KEY, QKV_PROJECTION_KEY
from vdn_h3.workspace import SamplingRun, StageWorkspace, active_run
from vdn_h3 import compiler_guard, device_pressure
from vdn_h3.runtime import RuntimeBufferOwner
from vdn_h3.spec import resolve_branch_weights
from vdn_h3.window import VDNLayout, full_coverage, window_bounds

_log = logging.getLogger("comfy.vdn")
_seen = collections.OrderedDict()
_MAX_SEEN = 128

VDN_EXTERNAL_SEQUENCE_KEY = "vdn_h3_external_sequence_v1"
VDN_EXTERNAL_SEQUENCE_API_VERSION = 2
VDN_EXTERNAL_SEQUENCE_MODE = "dense_gate_no_linear"

FLOW_STAGE_KEY = "h3_flow_stage"
FLOW_PARTITIONED_PROGRESSIVE_KEY = "h3_flow_partitioned_progressive_v1"
SAMPLING_ADMISSION_POLICY = "measured_workspace_v5"


def _once(key, message):
    if key in _seen:
        _seen.move_to_end(key)
        return
    _seen[key] = None
    while len(_seen) > _MAX_SEEN:
        _seen.popitem(last=False)
    _log.info("[vdn] %s", message)


class VDNState:
    """One Apply-VDN application's config, branch ownership and runtime resources."""

    def __init__(self, name, cfg, branches, num_heads, head_dim,
                 managed_weights=None, retain_buffers=False):
        self.name = name
        self.cfg = cfg
        self.branches = branches
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.managed_weights = managed_weights
        self.softmax_backend = "grouped"
        self.query_position_owner_generation = "vdn-" + uuid.uuid4().hex
        self.runtime = RuntimeBufferOwner(retain_buffers, defer_factor_checks=True)
        self.workspace = StageWorkspace()
        self._layout = contextvars.ContextVar(f"vdn_layout_{id(self)}", default=None)

    @property
    def layout(self):
        return self._layout.get()

    @property
    def retain_buffers(self):
        return self.runtime.retain

    def finish_attention_factorizations(self):
        # Streamed weights must finish their use before the next block queues
        # another transfer. Batch its text/video statuses at this boundary;
        # resident weights can batch all blocks at the prediction boundary.
        if self.managed_weights is None:
            resources = self.runtime.current()
            if resources is not None:
                resources.check_cholesky_statuses()

    def _stream_weights(self, index, device, dtype):
        return resolve_branch_weights(self.branches[index].w, device, dtype)

    def prefetch_next_weights(self, index, device, dtype):
        if self.managed_weights is not None:
            return

        resources = self.runtime.current()
        if (resources is None or not resources.retain
                or torch.device(device).type != "cuda"):
            return

        placement = (str(torch.device(device)), dtype)
        next_index = (index + 1) % len(self.branches)
        if self.branches[next_index] is not None:
            next_key = (next_index, *placement)
            resources.prefetch_request(
                next_key,
                lambda i=next_index, d=device, t=dtype: self._stream_weights(i, d, t),
            )

    def weights_on(self, index, device, dtype, *, prefetch_next=True):
        if self.managed_weights is not None:
            return self.managed_weights.weights_on(index, device, dtype)

        resources = self.runtime.current()
        if (resources is None or not resources.retain
                or torch.device(device).type != "cuda"):
            return self._stream_weights(index, device, dtype)

        placement = (str(torch.device(device)), dtype)
        prefetch_key = (index, *placement)
        hit = resources.prefetch_take(prefetch_key)
        if hit is None:
            hit = self._stream_weights(index, device, dtype)

        if prefetch_next:
            self.prefetch_next_weights(index, device, dtype)
        return hit


def layout_from_payload(payload, x, context, cfg):
    payload = payload or {}
    layout = payload.get("layout")
    video_x = x[0]
    padded = comfy.ldm.common_dit.pad_to_patch_size(video_x, (1, 2, 2))
    latent_t, lat_h, lat_w = padded.shape[2], padded.shape[3], padded.shape[4]
    audio_t = x[1].shape[-1]
    text_len = context.shape[1]
    signature = (text_len, latent_t, lat_h, lat_w, audio_t)
    if layout is None or layout.signature != signature:
        layout = minimax_model.PackedLayout(
            text_len, latent_t, lat_h, lat_w, audio_t,
            keyframes=payload.get("keyframes"), refs=payload.get("refs"))
    video_seg = next(s for s in layout.segments if s[2] == "video")
    text_seg = next(s for s in layout.segments if s[2] == "text")
    tokens_per_frame = (lat_h // 2) * (lat_w // 2)
    return VDNLayout(
        video_seg[0], video_seg[1],
        (video_seg[1] - video_seg[0]) // tokens_per_frame,
        tokens_per_frame, (lat_h // 2, lat_w // 2),
        text_seg[0], text_seg[1] - text_seg[0], layout.seq_len,
        cfg["radius"], cfg["chunk"], cfg["anchor_frames"],
    )


def make_layout_wrapper(state):
    def wrap(executor, *args, **kwargs):
        layout = layout_from_payload(
            kwargs.get("minimax_payload"), args[0], args[2], state.cfg)
        with state.runtime.execution():
            token = state._layout.set(layout)
            _once(
                ("layout", layout.seq_len, layout.num_frames, layout.tokens_per_frame,
                 tuple(layout.bounds), layout.anchor_frames, state.retain_buffers),
                f"layout: seq {layout.seq_len}, video [{layout.video_start}, "
                f"{layout.video_end}), F={layout.num_frames}, S={layout.tokens_per_frame}, "
                f"window={'dense' if layout.full_cover else layout.bounds[0]}, "
                f"buffers={'retained' if state.retain_buffers else 'transient'}",
            )
            try:
                result = executor(*args, **kwargs)
                run = active_run.get()
                if run is not None:
                    run.sample()
                return result
            except comfy.model_management.InterruptProcessingException:
                # All persistent scratch belongs to this VDNState, so a cancelled
                # execution can release it without touching another node/model.
                state.runtime.clear()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                raise
            finally:
                state._layout.reset(token)
    return wrap


def _base_attention(attn, x, rope_freqs, transformer_options):
    transformer_options = transformer_options or {}
    s = x.shape[0]
    q, k, v = attn.qkv_proj(x).split(attn.heads * attn.head_dim, dim=-1)
    v = v.view(s, attn.heads, attn.head_dim)
    if rope_freqs is not None:
        q = q.view(1, s, attn.heads, attn.head_dim)
        k = k.view(1, s, attn.heads, attn.head_dim)
        qw = comfy.model_management.cast_to(attn.q_norm.weight, device=x.device)
        kw = comfy.model_management.cast_to(attn.k_norm.weight, device=x.device)
        rot = rope_freqs.shape[-3] * 2
        if comfy.model_management.in_training:
            q, k = comfy.quant_ops.ck.rms_rope_split_half(
                q, k, rope_freqs, qw, kw, epsilon=attn.q_norm.eps, rot_dim=rot)
        else:
            comfy.quant_ops.ck.rms_rope_split_half_(
                q, k, rope_freqs, qw, kw, epsilon=attn.q_norm.eps, rot_dim=rot)
        q, k = q[0], k[0]
    else:
        q = attn.q_norm(q.view(s, attn.heads, attn.head_dim))
        k = attn.k_norm(k.view(s, attn.heads, attn.head_dim))
    q = AttentionTensorContainer(q.transpose(0, 1).unsqueeze(0))
    k = AttentionTensorContainer(k.transpose(0, 1).unsqueeze(0))
    v = AttentionTensorContainer(v.transpose(0, 1).unsqueeze(0))
    out = optimized_attention(
        q, k, v, attn.heads, mask=None, skip_reshape=True,
        transformer_options=transformer_options)
    return attn.out_proj(out.squeeze(0))


def _external_reduced_sequence_active(transformer_options, layout, sequence_rows, rope_freqs):
    contract = transformer_options.get(VDN_EXTERNAL_SEQUENCE_KEY)
    if isinstance(contract, dict) and contract.get("api") == 2:
        if contract.get("mode") != VDN_EXTERNAL_SEQUENCE_MODE or contract.get("topology") != "mixed_grid_low_suffix":
            raise RuntimeError("VDN external mixed-sequence contract mode/topology is unsupported")
        names = ("native_sequence_rows", "sequence_rows", "video_start", "temporal", "prefix_t",
                 "source_rows_per_frame", "prefix_rows_per_frame")
        if any(type(contract.get(name)) is not int for name in names):
            raise RuntimeError("VDN mixed-sequence counts must be integers")
        native, actual, start, temporal, prefix, source_rows, prefix_rows = (contract[name] for name in names)
        if (native != layout.seq_len or actual != sequence_rows or start != layout.video_start
                or temporal != layout.num_frames or source_rows != layout.tokens_per_frame
                or not 0 < prefix < temporal or not 0 < source_rows < prefix_rows
                or native != start + temporal * source_rows
                or actual != start + prefix * prefix_rows + (temporal - prefix) * source_rows):
            raise RuntimeError("VDN mixed-sequence contract does not match the native layout and current stream")
        if rope_freqs is None or rope_freqs.ndim < 2 or int(rope_freqs.shape[1]) != sequence_rows:
            raise RuntimeError("VDN mixed sequence requires matching explicit RoPE rows")
        return True
    if sequence_rows == layout.seq_len:
        if contract is not None:
            raise RuntimeError("VDN full native sequence received a stale external-sequence contract")
        return False
    if sequence_rows > layout.seq_len:
        raise RuntimeError(
            f"VDN packed sequence length {sequence_rows} exceeds published layout {layout.seq_len}")

    if not isinstance(contract, dict):
        raise RuntimeError(
            "VDN received a reduced packed sequence without an explicit external-sequence contract")
    if int(contract.get("api", -1)) != 1:
        raise RuntimeError("VDN external reduced-sequence contract API is unsupported")
    if contract.get("mode") != VDN_EXTERNAL_SEQUENCE_MODE:
        raise RuntimeError("VDN external reduced-sequence contract mode is unsupported")
    if int(contract.get("full_sequence_rows", -1)) != layout.seq_len:
        raise RuntimeError("VDN external reduced-sequence full-row count does not match the published layout")
    if int(contract.get("reduced_sequence_rows", -1)) != sequence_rows:
        raise RuntimeError("VDN external reduced-sequence row count does not match the current hidden stream")
    if rope_freqs is not None and (rope_freqs.ndim < 2 or int(rope_freqs.shape[1]) != sequence_rows):
        raise RuntimeError("VDN external reduced sequence requires RoPE rows matching the reduced hidden stream")
    return True


def make_vdn_forward(attn, state, block_index):
    heads, head_dim = attn.heads, attn.head_dim
    inner = heads * head_dim
    qkv_proj, out_proj = attn.qkv_proj, attn.out_proj
    q_norm, k_norm = attn.q_norm, attn.k_norm
    base_branch = state.branches[block_index]
    cfg = state.cfg

    def vdn_forward(x, rope_freqs=None, transformer_options=None):
        transformer_options = transformer_options or {}
        layout = state.layout
        if layout is None or base_branch is None:
            return _base_attention(attn, x, rope_freqs, transformer_options)

        # ModelPatcher clones share VDNState. Keep the small lazy backend selector on
        # an execution-local shallow branch copy so simultaneous geometry cannot race.
        branch = copy.copy(base_branch)
        branch._backend = None
        branch._backend_key = None

        # The partitioned low/probe path must preserve raw heterogeneous Q/K/V rows
        # through its in-place RoPE step and may retain that scratch across calls.
        # This ordinary native path no longer consumes activation_scratch at all:
        # its learned complement is computed before RoPE below. Drop any retained
        # partitioned entry before allocating this call's target-grid QKV so stale
        # low-grid raw copies cannot survive into the high-stage memory peak.
        resources = state.runtime.current()
        if resources is not None:
            resources.release_activation_scratch()

        s = x.shape[0]
        external_reduced = _external_reduced_sequence_active(
            transformer_options, layout, s, rope_freqs)
        if external_reduced:
            external_kind = (
                "mixed" if transformer_options[VDN_EXTERNAL_SEQUENCE_KEY].get("api") == 2 else "reduced")
            _once(
                ("external-reduced", layout.seq_len, s),
                f"external {external_kind} sequence {s}/{layout.seq_len}: using dense gated "
                "attention with the geometry-dependent linear complement disabled",
            )

        device, dtype = x.device, x.dtype
        projection = transformer_options.get(QKV_PROJECTION_KEY)
        if projection is None:
            q, k, v = qkv_proj(x).split(inner, dim=-1)
        else:
            if not callable(projection):
                raise RuntimeError("VDN bounded QKV producer must be callable")
            q, k, v = projection(qkv_proj, x, heads, head_dim)
            if (
                any(not isinstance(t, torch.Tensor) or t.shape != (s, heads, head_dim)
                    or t.dtype != dtype or t.device != device or not t.is_contiguous()
                    for t in (q, k, v))
                or len({t.untyped_storage().data_ptr() for t in (q, k, v)}) != 3
            ):
                raise RuntimeError("VDN bounded QKV producer violated the independent BF16 carrier contract")
        v = v.view(s, heads, head_dim)
        q_raw = q.view(s, heads, head_dim)
        k_raw = k.view(s, heads, head_dim)

        window_active = not layout.full_cover and not external_reduced
        linear_active = window_active and cfg.get("linear_enabled", True)

        # The learned linear complement consumes the raw pre-QK-norm/pre-RoPE Q/K/V
        # rows, but it is independent of the softmax branch. Compute and project it
        # while those raw views are still valid instead of copying the complete video
        # and text Q/K/V payload into long-lived activation scratch. At the production
        # seven-reference high grid this removes the large raw-QKV preservation buffer
        # from the softmax-attention peak while preserving the exact branch arithmetic.
        linear_projection = None
        precomputed_softmax_gate = None
        if linear_active:
            a, b = layout.video_start, layout.video_end
            text_x = text_k_raw = text_v_raw = None
            if branch.enable_text_state and layout.text_len:
                ta, tb = layout.text_start, layout.text_start + layout.text_len
                text_x = x[ta:tb]
                text_k_raw = k_raw[ta:tb]
                text_v_raw = v[ta:tb]

            # Preserve the original branch-weight lookahead timing. Starting the
            # next-block prefetch here would make streamed checkpoint weights overlap
            # the current block's high-memory softmax lifetime, undoing part of the
            # raw-QKV lifetime reduction below.
            weights = state.weights_on(
                block_index, device, dtype, prefetch_next=False)
            readout = branch.readout(
                weights,
                x[a:b],
                q_raw[a:b],
                k_raw[a:b],
                v[a:b],
                layout.num_frames,
                layout.tokens_per_frame,
                layout.bounds,
                frame_size=layout.frame_size,
                text_x=text_x,
                text_k_raw=text_k_raw,
                text_v_raw=text_v_raw,
                skip_ends=(cfg["anchor_frames"] == "both"),
            )
            linear_projection = F.linear(
                readout.type_as(x), weights["to_out_linear.weight"])
            if cfg["enable_softmax_gate"]:
                precomputed_softmax_gate = torch.sigmoid(F.linear(
                    x,
                    weights["softmax_gate.up.weight"],
                    weights["softmax_gate.up.bias"],
                ))
            del readout, weights, text_x, text_k_raw, text_v_raw

        if rope_freqs is not None:
            q4 = q.view(1, s, heads, head_dim)
            k4 = k.view(1, s, heads, head_dim)
            qw = comfy.model_management.cast_to(q_norm.weight, device=device)
            kw = comfy.model_management.cast_to(k_norm.weight, device=device)
            rot = rope_freqs.shape[-3] * 2
            comfy.quant_ops.ck.rms_rope_split_half_(
                q4, k4, rope_freqs, qw, kw, epsilon=q_norm.eps, rot_dim=rot)
            q, k = q4[0], k4[0]
            del q4, k4
        else:
            q = q_norm(q_raw)
            k = k_norm(k_raw)
        # Q and K already pin the packed projection through grouped RoPE
        # attention. The read-only strided consumer can use V in place.
        # Preserve independent V for foreign providers and transformations.
        provider = transformer_options.get(KEY_V4)
        share_v = (
            window_active and rope_freqs is not None and state.softmax_backend == "grouped"
            and not torch.is_grad_enabled() and transformer_options.get(PREPROCESS_KEY) is None
            and getattr(provider, "_vdn_readonly_strided_value_v1", False) is True
        )
        if projection is None and not share_v:
            v = v.clone()

        if window_active:
            backend = state.softmax_backend
            if backend == "flex":
                from vdn_h3.window import window_softmax_flex
                try:
                    softmax_out = window_softmax_flex(
                        q, k, v, layout.video_start, layout.video_end,
                        layout.num_frames, layout.tokens_per_frame, layout.bounds,
                        head_dim ** -0.5, anchor_frames=cfg["anchor_frames"])
                except Exception as exc:
                    backend = "grouped"
                    _log.warning(
                        "[vdn] flex attention failed (%s); falling back to grouped SDPA "
                        "for this execution", exc)
            if backend != "flex":
                from vdn_h3.retained import window_softmax_grouped_runtime
                softmax_out = window_softmax_grouped_runtime(
                    q, k, v, layout.video_start, layout.video_end,
                    layout.num_frames, layout.tokens_per_frame, layout.bounds,
                    head_dim ** -0.5, anchor_frames=cfg["anchor_frames"],
                    transformer_options=transformer_options,
                    query_position_owner=state.query_position_owner_generation)
        else:
            qc = AttentionTensorContainer(q.transpose(0, 1).unsqueeze(0))
            kc = AttentionTensorContainer(k.transpose(0, 1).unsqueeze(0))
            vc = AttentionTensorContainer(v.transpose(0, 1).unsqueeze(0))
            softmax_out = optimized_attention(
                qc, kc, vc, heads, mask=None, skip_reshape=True,
                transformer_options=transformer_options).squeeze(0).reshape(s, heads, head_dim)

        del q, k, v, q_raw, k_raw

        if linear_active:
            # Before this lifetime change weights_on() ran after softmax and launched
            # one-block lookahead from here. Keep that ordering so asynchronous
            # streamed weights do not become an additional attention-peak resident.
            state.prefetch_next_weights(block_index, device, dtype)

        if cfg["enable_softmax_gate"]:
            if precomputed_softmax_gate is None:
                weights = state.weights_on(block_index, device, dtype)
                gate = torch.sigmoid(F.linear(
                    x, weights["softmax_gate.up.weight"],
                    weights["softmax_gate.up.bias"]))
            else:
                gate = precomputed_softmax_gate
            flat = (
                softmax_out
                * gate.view(s, heads, 1).to(softmax_out.dtype)
            ).reshape(s, -1)
        else:
            flat = softmax_out.reshape(s, -1)
        del softmax_out
        out = out_proj(flat.type_as(x))

        if linear_projection is not None:
            out[layout.video_start:layout.video_end] += linear_projection
        state.finish_attention_factorizations()
        return out

    def query_position_plan(options, layout):
        # Preflight is valid only for the native grouped path. External/reduced and
        # Flex paths remain actual-only; do not read state.layout here.
        if base_branch is None or state.softmax_backend != "grouped":
            return None
        options = options or {}
        if options.get(VDN_EXTERNAL_SEQUENCE_KEY) is not None:
            return None
        try:
            return native_plan_summary(layout, cfg, state.query_position_owner_generation)
        except (AttributeError, KeyError, TypeError, ValueError):
            return None

    vdn_forward._vdn_forward = True
    vdn_forward._vdn_bounded_projection_api = 1
    vdn_forward._vdn_external_sequence_api = VDN_EXTERNAL_SEQUENCE_API_VERSION
    vdn_forward.vdn_query_position_plan_v1 = query_position_plan
    return vdn_forward


def _cuda_allocator_snapshot(device=None):
    if not torch.cuda.is_available():
        return None
    try:
        device = torch.device(device or comfy.model_management.get_torch_device())
        if device.type != "cuda":
            return None
        return {
            "allocated_mib": torch.cuda.memory_allocated(device) / (1 << 20),
            "reserved_mib": torch.cuda.memory_reserved(device) / (1 << 20),
        }
    except Exception:
        return None


_sampling_shapes = contextvars.ContextVar("vdn_sampling_shapes", default=None)


def _history_bytes(model, noise_shape, options, stage):
    """Estimate the Spectrum history that this sampler's steps can fill."""
    binding = options.get("spectrum_h3_binding") if isinstance(options, dict) else None
    config = getattr(getattr(binding, "runtime", None), "config", None)
    if (stage == "probe" or not getattr(config, "enabled", False)
            or getattr(config, "history_storage", None) != "vram"):
        return 0
    slots = getattr(config, "max_history", None)
    net = getattr(model.model, "diffusion_model", None)
    if (type(slots) is not int or slots <= 0 or len(noise_shape) != 3
            or tuple(noise_shape[:2]) != (1, 1)
            or getattr(net, "patch_size", None) != (1, 2, 2)):
        return 0
    width = getattr(net, "hidden_size", None)
    video = getattr(net, "latents_dim", None)
    audio = getattr(net, "audio_latents_dim", None)
    dtype = getattr(model.model, "get_dtype_inference", model.model_dtype)()
    if (not all(type(n) is int and n > 0 for n in (width, video, audio))
            or dtype not in (torch.float16, torch.bfloat16, torch.float32)):
        return 0
    # Flow can resize the noise inside an outer wrapper. In that case use
    # the current packed length and the largest per-token input width.
    length = noise_shape[2]
    stride = max(video * 4, audio)
    rows = (length + stride - 1) // stride
    shapes = _sampling_shapes.get()
    if shapes is not None:
        v, a = shapes
        if (v[:2] == (1, video) and a[:2] == (1, audio)
                and math.prod(v) + math.prod(a) == length):
            rows = v[2] * ((v[3] + 1) // 2) * ((v[4] + 1) // 2) + a[2] * a[3]
    run = active_run.get()
    if run is not None and run.steps is not None:
        slots = min(slots, run.steps)
    return rows * width * dtype.itemsize * slots


def _stage_demand(model, noise_shape, conds, stage, history_bytes, workspace):
    """Return Core's estimate, its inference share, and the predicted workspace."""
    memory_required, minimum = comfy.sampler_helpers.estimate_memory(model, noise_shape, conds)
    _models, inference_memory = comfy.sampler_helpers.get_additional_models(
        conds, model.model_dtype(),
    )
    # Core's estimate covers a doubled conditional batch. Its minimum covers the
    # single batch that Core falls back to when memory is short.
    basis = int(minimum + inference_memory + history_bytes)
    run = active_run.get()
    key = (history_bytes > 0, stage, tuple(noise_shape), run.steps if run is not None else None)
    demand, source = (basis, "estimated") if workspace is None else workspace.predict(key, basis)
    return memory_required, inference_memory, basis, key, demand, source


@contextmanager
def _known_workspace(model, noise_shape, conds, stage, history_bytes, workspace):
    """Let Core prepare with a known workspace instead of its larger estimate."""
    if workspace is None or not workspace.records:
        yield
        return
    _, inference, _, _, demand, source = _stage_demand(
        model, noise_shape, conds, stage, history_bytes, workspace)
    if source == "estimated":
        yield
        return
    base = model.model
    original = base.memory_required
    previous = vars(base).get("memory_required")
    limit = max(0, demand - inference)  # Core adds the inference share itself.
    base.memory_required = lambda *args, **kwargs: min(original(*args, **kwargs), limit)
    try:
        yield
    finally:
        if previous is None:
            del base.memory_required
        else:
            base.memory_required = previous


def _reserve_prepared_sampling_memory(model, noise_shape, conds, additional_models, device, stage, *, runtime=None, history_bytes=0, workspace=None):
    # Core has now reconciled clones/patches and loaded conditioning, nested
    # and hook-provided models. Reserve scratch without evicting that set.
    memory_required, inference_memory, basis, key, demand, demand_source = _stage_demand(
        model, noise_shape, conds, stage, history_bytes, workspace,
    )
    minimum = comfy.model_management.minimum_inference_memory()
    reserve = comfy.model_management.extra_reserved_memory()
    known = demand_source != "estimated"
    required = max(minimum, (demand if known else memory_required + inference_memory) + reserve)
    # Core counts idle pool blocks as free. The device does not, so its target
    # includes the expected pool growth above the live tensors. Idle blocks
    # offset it only as far as an earlier run of this stage reused them.
    idle, reusable = (0, 0) if workspace is None else workspace.pool(key, basis)
    physical_target = max(minimum, demand + idle + device_pressure.shared_reserve())

    required_models = dict.fromkeys([model, *additional_models])
    for required_model in tuple(required_models):
        required_models.update(dict.fromkeys(required_model.model_patches_models()))
    keep_loaded = []
    kept_resident_h3 = 0
    for loaded in tuple(comfy.model_management.current_loaded_models):
        resident = loaded.model
        if resident is None or loaded.device != device:
            continue
        if any(required_model.is_clone(resident) for required_model in required_models):
            keep_loaded.append(loaded)
            kept_resident_h3 += int(model.is_clone(resident))

    before_allocator = _cuda_allocator_snapshot(device)
    free_before = comfy.model_management.get_free_memory(device)
    free_after = free_before
    reclaimed_scratch = None
    reclaim_elapsed_ms = 0.0
    scratch_cache_trimmed = False
    if free_after < required and runtime is not None:
        # A prior sampler can leave disposable scan/window buffers in this
        # model's idle pool. Reclaim those before evicting TE/VAE residency or
        # reporting OOM. Never clear an actively leased execution pool.
        started = time.perf_counter()
        reclaimed_scratch = runtime.try_release_retained()
        if reclaimed_scratch is not None:
            # Core counts reusable CUDA allocator blocks as free. Recheck
            # immediately after releasing VDN's idle scratch; synchronizing
            # and trimming the whole allocator is only necessary if the
            # target remains unmet (e.g. pending-stream frees).
            free_after = comfy.model_management.get_free_memory(device)
            if free_after < required:
                if device_pressure.tracing():
                    _log.info("[vdn] pre-trim stage=%s device_memory=%s", stage, device_pressure.snapshot(device))
                comfy.model_management.soft_empty_cache()
                scratch_cache_trimmed = True
                free_after = comfy.model_management.get_free_memory(device)
        reclaim_elapsed_ms = (time.perf_counter() - started) * 1000.0

    eviction_started = time.perf_counter()
    # Core's disable-smart-memory option ignores finite free_memory targets.
    # Avoid calling it at all when the requested headroom already fits.
    unloaded = []
    eviction_passes = 0
    if free_after < required:
        # A partial unload's reported bytes can exceed the allocator's observed
        # recovery. Reconcile one remaining shortfall only after real progress;
        # never loop indefinitely or evict a prepared model to satisfy it.
        for _ in range(2):
            unloaded.extend(comfy.model_management.free_memory(
                required, device, keep_loaded=keep_loaded,
            ))
            eviction_passes += 1
            observed_free = comfy.model_management.get_free_memory(device)
            stop = observed_free >= required or observed_free <= free_after
            free_after = observed_free
            if stop:
                break
    eviction_elapsed_ms = (time.perf_counter() - eviction_started) * 1000.0
    pressure = None
    pressure_started = monotonic()
    if free_after >= required:
        pressure = device_pressure.protect_workspace(
            device, keep_loaded, physical_target,
            runtime, reclaimed_scratch is not None, pool_credit=reusable,
        )
        pressure.update(history_bytes=history_bytes, demand_bytes=demand, demand_source=demand_source,
                        pool_bytes=idle)
        if pressure.get("moved") is not None or "after_pool_trim" in pressure:
            free_after = comfy.model_management.get_free_memory(device)
    pressure_elapsed_ms = (monotonic() - pressure_started) * 1000.0
    after_allocator = _cuda_allocator_snapshot(device)
    _log.info(
        "[vdn] sampling admission policy=%s stage=%s unloaded=%d "
        "kept_resident_h3=%d kept_required=%d eviction_elapsed_ms=%.3f "
        "required_mib=%.3f free_before_mib=%.3f free_after_mib=%.3f "
        "eviction_requested=%s eviction_passes=%d target_met=%s unloaded_models=%s "
        "scratch_reclaim=%s reclaim_elapsed_ms=%.3f scratch_cache_trimmed=%s "
        "allocator_before=%s allocator_after=%s estimate_bytes=%s inference_bytes=%s physical_ms=%.3f physical=%s",
        SAMPLING_ADMISSION_POLICY,
        stage,
        len(unloaded),
        kept_resident_h3,
        len(keep_loaded),
        eviction_elapsed_ms,
        required / (1 << 20),
        free_before / (1 << 20),
        free_after / (1 << 20),
        eviction_passes > 0,
        eviction_passes,
        free_after >= required,
        tuple(type(item.model.model).__name__ for item in unloaded if item.model is not None),
        reclaimed_scratch,
        reclaim_elapsed_ms,
        scratch_cache_trimmed,
        before_allocator,
        after_allocator, memory_required, inference_memory, pressure_elapsed_ms, pressure,
    )
    if free_after < required:
        raise torch.cuda.OutOfMemoryError(
            "VDN sampling admission could not reserve its finite workspace target "
            f"on {device}: required {required / (1 << 20):.3f} MiB, "
            f"available {free_after / (1 << 20):.3f} MiB. "
            "Prepared sampling models were preserved."
        )
    run = active_run.get()
    if run is not None:
        run.begin(device, key, basis, trim=bool(pressure and pressure.get("pool_credit")))


def make_prepare_sampling_memory_wrapper(state):
    """Reserve the stage's workspace after Core prepares the required models."""

    def wrap(
        executor,
        model,
        noise_shape,
        conds,
        model_options=None,
        force_full_load=False,
        force_offload=False,
    ):
        prepare_started = None
        stage = None
        if state.retain_buffers:
            device = torch.device(
                getattr(
                    model,
                    "load_device",
                    comfy.model_management.get_torch_device(),
                )
            )
            if device.type == "cuda":
                transformer = (
                    model_options.get("transformer_options")
                    if isinstance(model_options, dict)
                    else None
                )
                stage = (
                    transformer.get(FLOW_STAGE_KEY)
                    if isinstance(transformer, dict)
                    else None
                )
                prepare_started = time.perf_counter()
        history = 0
        scope = nullcontext()
        if prepare_started is not None:
            history = _history_bytes(model, noise_shape, model_options, stage)
            if not force_offload:
                scope = _known_workspace(
                    model, noise_shape, conds, stage, history, getattr(state, "workspace", None))
        success = False
        try:
            with scope:
                result = executor(
                    model,
                    noise_shape,
                    conds,
                    model_options=model_options,
                    force_full_load=force_full_load,
                    force_offload=force_offload,
                )
            success = True
        finally:
            if prepare_started is not None:
                _log.info(
                    "[vdn] sampling preparation stage=%s success=%s prepare_elapsed_ms=%.3f",
                    stage,
                    success,
                    (time.perf_counter() - prepare_started) * 1000.0,
                )
        if prepare_started is None:
            return result

        prepared_conds, additional_models = result[1:]
        try:
            _reserve_prepared_sampling_memory(
                model, noise_shape, prepared_conds, additional_models, device, stage,
                runtime=getattr(state, "runtime", None),
                history_bytes=history,
                workspace=getattr(state, "workspace", None),
            )
        except BaseException:
            # Core has not returned this prepared set to the sampler's cleanup
            # lifetime yet. Release additional-model execution state on failure.
            try:
                comfy.sampler_helpers.cleanup_models(prepared_conds, additional_models)
            except BaseException:
                _log.exception("[vdn] additional-model cleanup failed after sampling admission failure")
            raise
        return result

    return wrap


def make_outer_release_wrapper(state):
    """Release retained VDN scratch once a Flow progressive sample is quiescent.

    Wrapper ordering is deliberately not assumed. If VDN wraps Flow, the persistent
    progressive contract is visible with no active sub-stage and release happens
    after the complete Flow OUTER_SAMPLE. If Flow wraps VDN, low-stage scratch is
    retained through the exact probe, then released after probe before the native
    target-grid high stage allocates its QKV/live attention state. High releases
    again at the terminal boundary. A failing progressive sub-sample releases
    immediately.
    """

    def wrap(executor, *args, **kwargs):
        guider = getattr(executor, "class_obj", None)
        model_options = getattr(guider, "model_options", None)
        progressive = (
            isinstance(model_options, dict)
            and FLOW_PARTITIONED_PROGRESSIVE_KEY in model_options
        )
        transformer = (
            model_options.get("transformer_options")
            if isinstance(model_options, dict)
            else None
        )
        stage = transformer.get(FLOW_STAGE_KEY) if isinstance(transformer, dict) else None
        shapes = kwargs.get("latent_shapes", args[8] if len(args) > 8 else None)
        packed = None
        if (isinstance(shapes, (list, tuple)) and len(shapes) == 2
                and all(isinstance(s, (list, tuple)) and len(s) == n
                        and all(type(d) is int and d > 0 for d in s)
                        for s, n in zip(shapes, (5, 4)))):
            packed = tuple(map(tuple, shapes))
        sigmas = kwargs.get("sigmas", args[3] if len(args) > 3 else None)
        steps = max(1, len(sigmas) - 1) if isinstance(sigmas, torch.Tensor) and sigmas.ndim == 1 else None
        workspace = getattr(state, "workspace", None)
        run = SamplingRun(workspace, steps) if workspace is not None and state.retain_buffers else None
        token = _sampling_shapes.set(packed)
        run_token = active_run.set(run)
        error = None
        try:
            result = executor(*args, **kwargs)
            if run is not None:
                run.commit()
            return result
        except BaseException as exc:
            error = exc
            if run is not None:
                run.fail(exc)
            raise
        finally:
            active_run.reset(run_token)
            _sampling_shapes.reset(token)
            release = bool(
                state.retain_buffers
                and progressive
                and (
                    error is not None
                    or stage is None
                    or stage in ("probe", "high")
                )
            )
            if release:
                if error is not None:
                    reason = "error"
                elif stage == "probe":
                    reason = "probe_to_high"
                elif stage == "high":
                    reason = "terminal_high"
                else:
                    reason = "outer_complete"
                before_allocator = _cuda_allocator_snapshot()
                retained = state.runtime.release_retained()
                # Probe -> high is an internal GPU-to-GPU handoff. Release
                # VDN's live scratch, but leave already allocated-and-freed
                # PyTorch CUDA cache blocks reusable for the immediately
                # following target-grid stage. Comfy's get_free_memory()
                # includes cached reusable bytes; a global soft_empty_cache()
                # here synchronizes every CUDA stream and reintroduces
                # allocator churn without increasing the next stage's usable
                # VRAM. Terminal/outer/error completion still trims before VAE
                # decode or cleanup.
                cache_trimmed = reason != "probe_to_high"
                if cache_trimmed:
                    comfy.model_management.soft_empty_cache()
                after_allocator = _cuda_allocator_snapshot()
                _log.info(
                    "[vdn] progressive runtime release stage=%s reason=%s error=%s "
                    "retained=%s cache_trimmed=%s allocator_before=%s allocator_after=%s",
                    stage,
                    reason,
                    type(error).__name__ if error is not None else None,
                    retained,
                    cache_trimmed,
                    before_allocator,
                    after_allocator,
                )

    return wrap

def apply_vdn(new_model, state):
    dm = new_model.get_model_object("diffusion_model")
    blocks = getattr(dm, "blocks", None)
    if blocks is None or not blocks or not hasattr(getattr(blocks[0], "attn", None), "qkv_proj"):
        raise RuntimeError(
            "ApplyVDNH3 requires ComfyUI MiniMax-H3 blocks[].attn.qkv_proj")
    if len(blocks) != len(state.branches):
        raise RuntimeError(
            f"VDN checkpoint has {len(state.branches)} blocks but the loaded base has "
            f"{len(blocks)}")
    for index, block in enumerate(blocks):
        key = f"diffusion_model.blocks.{index}.attn.forward"
        existing = new_model.object_patches.get(key)
        if existing is not None and not getattr(existing, "_vdn_forward", False):
            raise RuntimeError(
                f"VDN cannot safely replace existing object patch {key}; compose the "
                "other provider through Comfy transformer/model patch APIs instead")
        new_model.add_object_patch(key, make_vdn_forward(block.attn, state, index))
    new_model.add_wrapper_with_key(
        WrappersMP.DIFFUSION_MODEL, "vdn_h3", make_layout_wrapper(state))
    # APPLY_MODEL, not DIFFUSION_MODEL: the native forward decides whether to open
    # an AIMDO malloc graph before its DIFFUSION_MODEL wrappers run.
    new_model.add_wrapper_with_key(
        WrappersMP.APPLY_MODEL, "vdn_h3_compiler_guard",
        compiler_guard.make_apply_model_wrapper())
    new_model.add_wrapper_with_key(
        WrappersMP.PREPARE_SAMPLING,
        "vdn_h3_memory_admission",
        make_prepare_sampling_memory_wrapper(state),
    )
    new_model.add_wrapper_with_key(
        WrappersMP.OUTER_SAMPLE, "vdn_h3_runtime_release", make_outer_release_wrapper(state))
    _log.info(
        "[vdn] sampling admission installed policy=%s retained_buffers=%s "
        "fast_kernels=%s module_file=%s",
        SAMPLING_ADMISSION_POLICY,
        state.retain_buffers,
        getattr(state.branches[0], "fuse_epilogue", None),
        __file__,
    )
