# ComfyUI-VDN-H3-Plus

## v1.5.10 — coordinated release (17 October 2026)

| Component | Release | PRs |
| --- | --- | --- |
| VDN-H3-Plus | v1.5.10 | #41, #42, #43, #44 |
| Sol-H3 | v0.1.11 | #41 |
| Flow-Aligned Regenerate | v0.3.14 | #102, #103, #105, #107, #108 |
| H3 Continuum-Plus | v3.4.9 | #44, #46, #47 |

The merged VDN #41–#44 stack provides bounded pre-RoPE QKV ownership, stream-safe scratch reuse, optional exact grouped Sol K/V fusion and an automatic CUDA BF16 fused temporal short-conv with one-time canary/eager fallback. Keep the trained linear complement enabled: full Sol observations used 550/550 VDN linear executions, unlike Core MSA/BSA runs that suppressed 384/550. `fused_temporal` (auto/on/off) and `fast_kernels` are independent. [Temporal implementation and acceptance caveats](docs/LINEAR_TEMPORAL_KERNEL.md).


> **Plus fork:** This is the `xmarre` maintained Plus fork of [Saganaki22/ComfyUI-VDN-H3](https://github.com/Saganaki22/ComfyUI-VDN-H3). It preserves the upstream project's foundation while carrying additional features, integrations, fixes, and behavior that may intentionally diverge from upstream.

A ComfyUI port of the released [OpenVDN VDN-H3](https://github.com/OpenVDN/vdn-minimax-h3) hybrid-attention architecture for ComfyUI's native MiniMax-H3 model.

This xmarre fork keeps the released VDN checkpoint/math contract while adding current pruned/INT8 H3 support, stricter Comfy lifecycle handling, and the external mixed-grid sequence contract used by [MiniMax-H3 Flow-Aligned Regenerate](https://github.com/xmarre/MiniMax-H3-Flow-Aligned-Regenerate). For the 8-step DMD stage, users can either download the ready-made Comfy Kitchen INT8 ConvRot build or reproduce the same supported stage conversion locally with the included quantizer.

> The VDN model weights are separate from this repository and retain their upstream license. See [NOTICE](NOTICE) for implementation provenance and attribution.

## Install

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/xmarre/ComfyUI-VDN-H3-Plus.git ComfyUI-VDN-H3
```

Restart ComfyUI.

### Recommended: pre-quantized INT8 ConvRot VDN stage

For the released 8-step DMD/Turbo stage, the simplest path is the existing pre-quantized build:

[**drbaph/vdn-minimax-h3-int8-convrot-comfyui**](https://huggingface.co/drbaph/vdn-minimax-h3-int8-convrot-comfyui)

```bash
hf download drbaph/vdn-minimax-h3-int8-convrot-comfyui \
  --local-dir <ComfyUI>/models/vdn/vdn-minimax-h3-int8-convrot-comfyui
```

This is a pre-quantized build of the same released OpenVDN `stage-dmd-step-250` VDN stage, using the Comfy Kitchen INT8 ConvRot branch format supported by this node. It is not a separately trained VDN model. Use this unless you specifically want to reproduce the conversion yourself or quantize another supported stage.

The downloaded folder becomes the `vdn_checkpoint` entry.

#### Required companion for pruned/curve MiniMax-H3 bases

If the selected MiniMax-H3 diffusion model is one of Comfy-Org's `*_pruned_*` / curve-AdaLN checkpoints and the released VDN Turbo adapter is enabled, the VDN stage also needs the exact ~97 KB AdaLN pruning affine. The normal Comfy-Org `minimax_h3_*_pruned_bf16.safetensors` files do **not** contain `adaln_basis` or `adaln_mean`, so do not point `extract_h3_adaln_affine.py` at those files.

**Recommended pruned MiniMax-H3 model:** [xmarre/MiniMax-H3-Pruned-Ref-Delta-Fused-r1024-ComfyUI](https://huggingface.co/xmarre/MiniMax-H3-Pruned-Ref-Delta-Fused-r1024-ComfyUI). For normal use, select its **INT8 ConvRot** checkpoint. That is the recommended variant because it provides the speed advantage of the quantized model while remaining only slightly below the BF16 base in quality, and it preserves quality much better than the plain INT8 checkpoint. The plain INT8 variant is therefore not recommended when INT8 ConvRot is available.

The repaired BF16 checkpoint in the same repository deliberately retains `adaln_basis` and `adaln_mean`. You do **not** need to run the BF16 model to benefit from that: if the BF16 file remains installed under `models/diffusion_models` while the matching INT8 ConvRot derivative is selected, VDN-H3-Plus can resolve the affine from the BF16 sibling automatically and verify it against the loaded curve table. In that setup, **skip the sidecar download/copy below**. Keeping the repaired BF16 file beside the recommended INT8 ConvRot model is the simplest arrangement. If only the INT8 ConvRot derivative is installed, the ~97 KB sidecar is still required. The same affine discovery also works with the plain INT8 derivative, although that variant is not the recommended quality/speed trade-off.

The matching sidecars are published by [multimodalart/MiniMax-H3-Pruned](https://huggingface.co/multimodalart/MiniMax-H3-Pruned), whose provenance uses the corresponding Comfy-Org pruned curve tables unchanged:

- T2VA / FL2VA base: `transformer/adaln_affine.safetensors`
- Ref2VA base: `transformer_ref/adaln_affine.safetensors`

Install the one matching the loaded base as `<VDN stage>/adaln_affine.safetensors`. For example, for FL2VA/T2VA with the recommended INT8 ConvRot VDN stage:

```bash
TMP="$(mktemp -d)"
hf download multimodalart/MiniMax-H3-Pruned \
  transformer/adaln_affine.safetensors \
  --local-dir "$TMP"
cp "$TMP/transformer/adaln_affine.safetensors" \
  <ComfyUI>/models/vdn/vdn-minimax-h3-int8-convrot-comfyui/adaln_affine.safetensors
rm -rf "$TMP"
```

For Ref2VA, replace `transformer/adaln_affine.safetensors` with `transformer_ref/adaln_affine.safetensors` in both lines.

Dense/non-pruned MiniMax-H3 bases do not need this companion because their AdaLN input remains full-width.

### Official BF16 stages

You can instead download the original OpenVDN stage under `ComfyUI/models/vdn/` while preserving its directory structure, for example:

```bash
hf download OpenVDN/vdn-minimax-h3 \
  --include "stage-dmd-step-250/*" \
  --local-dir <ComfyUI>/models/vdn
```

Official stages include:

- `stage-dmd-step-250` — released 8-step DMD/Turbo stage;
- `stage-b-step-2000` — released Stage-B/default stage.

### Alternative: build your own INT8 ConvRot VDN stage

This repository includes `tools/quantize_vdn_branch_int8.py`, which converts an official OpenVDN stage into the same Comfy Kitchen INT8 ConvRot format already supported by the node.

After downloading the official stage, run from this repository checkout:

```bash
python tools/quantize_vdn_branch_int8.py \
  <ComfyUI>/models/vdn/stage-dmd-step-250
```

By default this creates the sibling stage:

```text
<ComfyUI>/models/vdn/stage-dmd-step-250-int8_convrot_comfyui/
```

with the quantized branch file:

```text
linear_branch/model_int8_convrot_comfyui.safetensors
```

The source stage is never modified. `model_spec.json`, adapters, and non-eligible tensors are preserved; only the supported VDN branch `F.linear` weights are quantized to Comfy Kitchen tensor-wise INT8 with ConvRot. The resulting stage is discovered through the normal `vdn_checkpoint` selector and works with the existing `branch_weights=auto` / `stream` paths.

Useful options:

```text
--out <dir>     choose a different output stage directory
--overwrite     replace an existing output directory
--cpu           quantize on CPU instead of CUDA (slower)
```

## Nodes

### Apply VDN-H3

| Input | Meaning |
|---|---|
| `vdn_checkpoint` | Stage directory under `models/vdn/` |
| `apply_turbo_adapter` | Apply the released Turbo/DMD adapter when the stage provides it |
| `strength` | Adapter strength; `1.0` is the released setting |
| `lora_mode` | `merge` or isolated runtime `bypass` |
| `branch_weights` | `auto`, `stream`, or `resident` |
| `retain_buffers` | `auto`, `on`, or `off` |
| `attention_backend` | `grouped` or opt-in `flex` |
| `verbose` | Additional runtime logging |

### Apply VDN-H3 Advanced

Adds independent Stage-B/Turbo strengths, optional compiled helpers, and explicit architecture ablations.

`architecture_mode=checkpoint` is the default for newly created nodes and uses `model_spec.json` exactly. Select `architecture_mode=override` only when intentionally changing `window_radius`, `window_chunk`, `anchor_frames`, `text_state`, or `linear_branch`.

## Adapter modes

### `lora_mode=merge`

Uses ordinary Comfy `ModelPatcher.add_patches()` weight ownership. This is the conservative reference path for matched output validation.

### `lora_mode=bypass`

v1.5.2 keeps ordinary VDN LoRA terms off both Comfy weight wrappers and mutable `module.forward` bypass chains. Each affected module receives one VDN-owned PyTorch **forward post-hook**. The normal module forward executes first, including any independently managed provider that chooses to wrap it, and VDN then adds its exact low-rank residual to the returned tensor.

The runtime contract is:

- VDN never replaces, splices, saves, or restores `module.forward`;
- VDN does not install `ModelPatcher.add_weight_wrapper()` / `weight_function` callbacks;
- all active VDN terms for one module are combined into one exact low-rank residual;
- adapter factors are staged onto the intended compute device when the VDN `PatcherInjection` is injected, before the first H3 forward;
- post-hook handles are generation-owned on the clone-shared inner model;
- applying a newer VDN clone replaces the previous VDN registration instead of accumulating deltas;
- ejecting an older/stale clone cannot remove the newer registration;
- another provider using Comfy `BypassForwardHook` remains outside VDN's ownership and its forward chain is never rewritten by VDN;
- fused INT8 `mlp.fc2` targets whose H3 fast path bypasses `module.forward` remain ordinary Comfy weight patches.

## Pruned / curve MiniMax-H3 bases

Supported pruned H3 checkpoints represent the original dense AdaLN timestep field approximately as:

```text
dense(t) ≈ mean + curve(t) @ basis
```

Released VDN Turbo adapters contain full-width AdaLN LoRAs. For an update `B @ A`, this fork projects it once into native curve coordinates:

```text
A_pruned   = A @ basis.T
bias_delta = B @ (A @ mean)
```

Both terms are required. VDN must resolve the matching `adaln_basis` + `adaln_mean` pair and fails closed rather than guessing or dropping incompatible AdaLN updates.

Ownership depends on adapter mode:

- `merge`: projected curve weight and constant bias use ordinary Comfy weight/bias patches;
- `bypass`: the exact projected low-rank residual plus constant bias are added by a post-forward hook on `adaln_proj.linear`; the pruned base weight and bias remain untouched.

This distinction matters on quantized/pruned H3. Earlier v1.5.x candidates that materialized the projected AdaLN terms in bypass mode were part of the remaining VDN-specific execution preceding the production CUDA failure boundary. The bypass path now avoids that base-weight mutation entirely.

For the standard Comfy-Org `*_pruned_*` single-file checkpoints, use the published ~97 KB sidecar described in [Required companion for pruned/curve MiniMax-H3 bases](#required-companion-for-prunedcurve-minimax-h3-bases). Those Comfy-Org files contain the collapsed curve table but omit `adaln_basis` and `adaln_mean`, so the extraction tool cannot recover the affine from them.

`tools/extract_h3_adaln_affine.py` remains available only for a matching source checkpoint that actually contains `adaln_basis` and `adaln_mean` (for example, a repaired/private artifact that deliberately retained the pruning auxiliaries):

```bash
python tools/extract_h3_adaln_affine.py \
  <source-containing-adaln_basis-and-adaln_mean.safetensors> \
  <ComfyUI>/models/vdn/<stage>/adaln_affine.safetensors
```

If that source also contains `adaln_t_table` / `time_embedder.table`, the tool records the table identity in the sidecar. Otherwise a deliberately stage-local sidecar is treated as an explicit companion. VDN still fails closed on any verified table mismatch and never silently drops the 51 released AdaLN updates.

## Branch weights and retained buffers

`branch_weights` controls the VDN linear branch and is independent from `lora_mode`.

- `auto` reserves still-unloaded H3 base-model bytes before deciding what VDN may keep resident. It uses resident BF16 branch weights when headroom is sufficient; otherwise it streams and prefers the native INT8 ConvRot branch when available.
- `stream` resolves one block at a time and can use one-block lookahead when retained buffers are enabled.
- `resident` registers ordinary BF16 branch weights as a Comfy-managed additional `ModelPatcher`.

`retain_buffers=on` reuses execution-owned scan/window/activation scratch. The retained pool belongs to one VDN state and is leased for one diffusion-model execution; nested/concurrent runs that cannot acquire it use isolated transient scratch.

### CUDA stream ownership

One-block branch prefetch copies weights on a dedicated CUDA producer stream and consumes them on the model stream. VDN records that consumer stream for every prefetched tensor and for the backing tensors of quantized branch weights under **both** the native allocator and `cudaMallocAsync`.

This intentionally differs from a blanket “skip `record_stream` under `cudaMallocAsync`” rule. PyTorch's async allocator still tracks non-creation usage streams before `cudaFreeAsync`; only redundant same-stream recording is unnecessary.

## Flow-Aligned Regenerate interoperability

VDN supports the external-sequence contracts used by MiniMax-H3 Flow-Aligned Regenerate:

- API 1 target-sparse compatibility;
- API 2 `mixed_grid_low_suffix` for a target-grid protected prefix plus a genuine low-grid generated suffix;
- API 4 partitioned exact-prefix sequences (`[target-grid head | reduced-grid tail]`). The native carrier is the reduced grid by default; Flow's opt-in target-band continuation declares a target-grid native carrier with `native_carrier_grid="target"`, and VDN validates Core's native layout against that declaration.

Partitioned inference computes the learned linear complement before in-place
RoPE on both uniform and heterogeneous grids, avoiding retained raw-QKV copies.
Mixed-grid readout honors the selected fused gather and output epilogue.
Diagnostic feature witnesses retain the copy path. Equal-grid partitions route
every local query group through the selected backend's native selection, as a
non-partitioned call does; only mixed-grid partitions force the protected-prefix
and first generated groups dense. Flow's recommended continuation
(`spatial_stage_control=progressive_uniform_source`, the default from Flow
v0.3.11) runs its reduced-grid low/probe clip and its target-grid high stage as
equal-grid partitions, as do Flow's domain streams.

Partitioned attention dispatches through Sol when Sol attention is selected and
otherwise through the optional `vdn_partitioned_attention_provider_v1` hook
(provider API 1), which Flow uses to run the selected ComfyUI attention backend.
Sol-H3 is therefore not required for partitioned continuation.

During an API-2 mixed sequence, VDN keeps the learned dense softmax gate active and disables only geometry-dependent local-window/linear-complement work that cannot be interpreted on the mixed lattice. The fresh target-grid stage returns to normal VDN execution automatically.

See [docs/MIXED_SEQUENCE_API.md](docs/MIXED_SEQUENCE_API.md) for the exact fail-closed contract.

## Legacy Advanced-node workflow compatibility

The original Advanced node had 14 positional widgets. v1.5 added `retain_buffers` and `architecture_mode`, which would shift values in workflows saved before ComfyUI emitted `widgets_values_named`.

The included frontend migration:

- publishes the original 14 names through `fallbackWidgetsValuesNames`;
- restores old positional values by name;
- inserts `retain_buffers="auto"`;
- inserts `architecture_mode="override"` for old workflows because those architecture fields historically applied unconditionally;
- preserves the short-lived 16-value positional layout without changing its semantics;
- leaves workflows that already contain `widgets_values_named` untouched.

Newly created nodes still default to `architecture_mode="checkpoint"`.

## Compatibility notes

- `grouped` is the portable attention backend and remains the default. `flex` is opt-in and falls back to grouped if unavailable.
- VDN's retained local-window operator uses exact SDPA and deliberately does not inherit model-level `transformer_options` attention overrides such as Sage/Kitchen backends.
- VDN owns the H3 attention object patch. Another extension that tries to own the same `diffusion_model.blocks.*.attn.forward` target is rejected rather than ambiguously stacked.
- Runtime LoRA/DoRA providers using Comfy's ordinary `BypassForwardHook` mechanism may coexist with VDN bypass. VDN does not join or rewrite that provider's forward chain.
- The AIMDO malloc-graph compatibility guard is an `APPLY_MODEL` wrapper on the VDN-patched model. It disables Comfy's model compiler for each VDN model evaluation, before the native MiniMax-H3 forward decides whether to record an allocation graph, and restores the setting afterward. A user-supplied `--disable-comfy-compiler` is never changed.
- Historical benchmark numbers in [Benchmarks.md](Benchmarks.md) predate the current lifecycle work and are not assigned to this runtime without matched measurement.

## Validation

v1.5.2 has explicit regression coverage for:

- exact ordinary post-forward LoRA math while `module.forward` remains externally owned;
- exact projected curve-AdaLN bypass math while the base curve weight/bias remain unchanged;
- VDN-first and external-provider-first coexistence with a real Comfy `BypassForwardHook`;
- VDN removal while the external provider remains live;
- clone-shared VDN replacement and stale-clone eject without accumulation;
- repeated pseudo-Continuum injection/ejection;
- injection-time adapter-factor staging;
- zero `weight_wrapper_patches` and zero VDN mutable-forward wrappers in active bypass mode;
- custom/quantized-like modules retaining their native weight path;
- cross-stream prefetch lifetime ownership under native and `cudaMallocAsync` allocators;
- exact retained-window SDPA semantics with no model-level attention-override leakage;
- current ComfyUI import/registration and the existing OpenVDN numerical/oracle suite.

CPU/oracle CI validates numerical and ownership contracts. The complete stacked RTX PRO 6000 workflow was also re-run on current ComfyUI with the corrected Untwist RoPE configuration and passed the release acceptance gate: no CUDA illegal-memory-access regression and normal artifact-free decoded video quality.

## Coordinated H3 release set

VDN-H3-Plus is released together with the other H3 components. Per-version
details are in [RELEASE_NOTES.md](RELEASE_NOTES.md) and [CHANGELOG.md](CHANGELOG.md).

| Component | Release | Included PRs |
| --- | --- | --- |
| Flow-Aligned Regenerate | [v0.3.11](https://github.com/xmarre/MiniMax-H3-Flow-Aligned-Regenerate/releases/tag/v0.3.11) | [#97](https://github.com/xmarre/MiniMax-H3-Flow-Aligned-Regenerate/pull/97) |
| Sol-H3 | [v0.1.10](https://github.com/xmarre/ComfyUI-Sol-H3/releases/tag/v0.1.10) | [#40](https://github.com/xmarre/ComfyUI-Sol-H3/pull/40) |
| VDN-H3-Plus | [v1.5.9](https://github.com/xmarre/ComfyUI-VDN-H3-Plus/releases/tag/v1.5.9) | [#39](https://github.com/xmarre/ComfyUI-VDN-H3-Plus/pull/39), [#40](https://github.com/xmarre/ComfyUI-VDN-H3-Plus/pull/40) |
| H3 Continuum-Plus | [v3.4.6](https://github.com/xmarre/ComfyUI-H3-Continuum-Plus/releases/tag/v3.4.6) | unchanged |
| Latent Upscaler-Plus | [v0.2.2](https://github.com/xmarre/Comfyui_Minimax_h3_latent_Upscaler-Plus/releases/tag/v0.2.2) | unchanged |

[Spectrum MiniMax H3 v0.2.28](https://github.com/xmarre/ComfyUI-Spectrum-MiniMax-H3/releases/tag/v0.2.28)
is the unchanged companion. Separate Keyless, audio-training and rejected
decoded-geometry experiments are outside this release set.

The tested Core adapter repair is
[ComfyUI #16783](https://github.com/Comfy-Org/ComfyUI/pull/16783).
For INT8 fused MLP runtime adapters, retain that ComfyUI Patcher PR overlay until
the repair is available upstream. The independent Core #16720 optimization is
not included in this release set.

## Upstream and licensing

- OpenVDN reference implementation: https://github.com/OpenVDN/vdn-minimax-h3
- Original ComfyUI port: https://github.com/Saganaki22/ComfyUI-VDN-H3
- This maintained fork: https://github.com/xmarre/ComfyUI-VDN-H3-Plus

Repository code is distributed under [Apache-2.0](LICENSE). Third-party model weights and repositories retain their own licenses. See [NOTICE](NOTICE) for attribution details.

### Internal Flow probe-to-high CUDA allocator reuse (draft)

VDN now releases **live** VDN-owned scratch at the probe→high boundary without
calling Core's globally synchronizing `soft_empty_cache()` in the middle of
a single progressive GPU generation. Cached inactive PyTorch allocations count
as free in Core's memory accounting and can be reused by the target-grid high
stage. The scratch-reclaim-first post-preparation admission policy
(`measured_workspace_v5`) now rechecks Core's free/reclaimable-memory estimate
immediately after idle-pool release. A successful release that meets the target
avoids the globally synchronizing allocator trim. If the target remains unmet,
admission still trims, reconciles the remaining deficit through Core's finite
model eviction and fails closed rather than silently risking OOM.
The [device-wide check](docs/SAMPLING_MEMORY_ADMISSION.md#device-wide-workspace-check) compares the [measured workspace](docs/SAMPLING_MEMORY_ADMISSION.md#measured-workspace) of each stage with physical free memory. It moves idle H3 text encoder weights only for the remaining deficit. With `cudaMallocAsync`, this check uses physical free bytes without credit for idle pool capacity.
Completion before VAE, outer completion, and error unwinding **still trim**.
This preserves live memory lifetime and numerical semantics. Runtime speed and
peak VRAM must still be established by matched RTX PRO 6000 A/B runs.

### Optional chunked projection accumulation

Set `VDN_DIRECT_CHUNKS=1` before startup to allow direct LoRA accumulation on private, bias-free 2D projection results from 32 through 256 MiB. This includes common sparse QKV slices. The default retains separate delta rounding in this size range. Fused accumulation can change low-precision rounding and sampled output. Other observers, gradients and unsupported layouts retain the functional path. No model conversion is needed.
