# Retained sampling memory admission

Retained VDN preparation reserves the GPU workspace of the next sampling stage. An unconditional
all-model purge would discard reusable text encoders and VAEs even when their
weights and the current sampling workspace fit together. Changing conditioning
would then require those models to be transferred again.

Core preparation runs first, exactly once, with the original model, shape,
conditioning, options and load/offload flags. Core controls clone switching,
weight-patch reconciliation, multi-device preparation and the required
conditioning, nested and hook-provided models. Preparation failures propagate
unchanged and do not enter VDN admission. If admission fails after preparation,
VDN cleans the prepared additional-model execution state because Core has not
yet handed that set to the sampler lifetime; cleanup failure does not replace
the original admission exception.

After successful preparation, VDN requests free memory equal to:

```
max(Core minimum inference memory,
    Core sampling estimate + conditioning inference memory + Core reserved memory)
```

The sampling estimate depends on resolution, length and conditioning. No fixed
allowance is added. Once a stage of this model has completed, its measured
workspace replaces the estimate. Weight loading has already
completed, so resident model bytes are not added again.

## Measured workspace

VDN resets the CUDA peak counters at admission and reads them after each model
evaluation. When a stage completes, it stores the peak above the admitted
baseline for that stage, latent shape, step count and history use. Core's target
counts live tensors only, because Core treats idle pool blocks as free.

The pool can grow past the live peak when its idle blocks do not fit the next
allocation. VDN stores that growth separately and adds it to the device-wide
target of the same stage (`pool_bytes`). Idle blocks from before the stage do not
count. A scaled size also scales this growth. An estimated size does not include it.

The device-wide check uses the first available source:

1. `measured`: the same stage completed before. References and text scale it.
2. `scaled`: a smaller stage completed, scaled by the ratio of both estimates.
3. `estimated`: Core's single-batch estimate plus the Spectrum history the
   steps can fill.

Core evicts models with an estimate for a doubled conditional batch. When the
size is measured or scaled, VDN caps that estimate at the known workspace during
Core's preparation. Otherwise Core would move idle weights before this check runs.

Idle blocks that remain after a trim can be unusable for a new size, because
their sizes do not fit its allocations. The device-wide check therefore counts
them only for a measured stage, and only up to the bytes that its latest run
reused (`pool_credit`). Scaled and estimated sizes need the whole workspace as
free device memory. When a stage relies on idle blocks, VDN trims the pool again
after a model evaluation if it holds more idle bytes than the device has free.

Measurements live with the applied VDN model and are lost when it is reloaded.
Interrupted stages are not stored. An out-of-memory error clears all of them.
A change in other nodes that raises memory use is unknown until the next stage
completes. Resetting the peak counters also affects other tools that read them.

## Originals of patched weights

Bypass mode patches the fused INT8 `mlp.fc2` weights. Core keeps the original of
each patched weight on the model's offload device. With `--highvram` that is the
GPU, so these weights would occupy it twice. VDN moves the originals to host
memory after the model loads, if the host has at least twice their size
available. Core restores them from there when the patches change. Merge mode and
patches from other nodes are unchanged.

## Reclaim and eviction

If memory is short, VDN first attempts to release **its own idle retained
scan/window/activation buffers** and rechecks Core's free/reclaimable-memory
estimate, which already includes reusable CUDA allocator blocks. It does not
globally synchronize and empty the cache when this release meets the target.
If the target remains unmet, VDN retains the existing allocator trim and
finite Core model-eviction fallback. A currently leased buffer pool is never
cleared or waited on by memory admission. This check runs
after Core's preparation and before the new sampler's model evaluation. It
avoids evicting reusable text encoders and VAEs merely to preserve scratch
left over from a completed VDN stage.

If available memory meets that target, VDN does not call `free_memory`.
This matters because Core's disable-smart-memory option can ignore finite
targets and unload all eligible models. Under pressure, VDN delegates the finite
request to Core without changing that user-selected policy.

Admission checks the observed free memory after eviction. If a partial unload
recovers memory but leaves a shortfall, one further finite request reconciles
that shortfall. Lack of progress stops immediately; at most two eviction passes
run. If the observed memory still misses the target, admission raises an
out-of-memory error before model evaluation and cleans the prepared additional
models. The requested target and protected set stay unchanged across both passes.

Admission protects loaded patchers that Core identifies as clones of the
prepared diffusion model, its prepared additional models and their weight-patch
backing models on the sampling device. Dead weak references and other-device
entries are excluded. Unrelated models remain eligible under memory pressure;
Core may partially unload them. The keep list is preparation-local and retains
no model or tensor across calls. CPU execution and execution without retained
buffers use the original delegate path.

## Device-wide workspace check

After the allocator target passes, retained CUDA sampling compares the
workspace above, plus a reserve for other applications, with UUID-matched NVML free bytes
and backend-specific allocator credit. CUDA free bytes never enter the NVML
sum. NVML cannot establish a process residency budget or guarantee that a
later allocation will fit. Set `VDN_PHYSICAL_ADMISSION=0` to disable the check.
Lifecycle tracing then still records the device counters.

The reserve is Core's `extra_reserved_memory`. Under WSL, the Windows desktop
uses the same device, but Core applies its Linux value there. The device-wide
check then uses Core's Windows value, unless `--reserve-vram` is set. Core's own
target does not change.

The native allocator credit excludes active and inactive split bytes.
With `cudaMallocAsync`, the device check uses NVML free bytes alone
(`supply=nvml_only`). Core still counts idle pool capacity. The driver
can expand the pool despite idle bytes when allocation sizes or stream
dependencies change. On a deficit VDN therefore trims the pool first and checks
the device again. Only the remaining deficit can move encoder weights.
Missing UUIDs, incompatible capacities, invalid counters and unsupported
backends leave the existing allocator policy in effect.

On a shortfall VDN first releases any remaining idle scratch and samples again.
One offload can then target a static, idle MiniMax H3 text encoder on
the sampling device. Patchers that share a module with a prepared or active
entry are excluded, because moving one clone moves all of them. Core moves
complete modules and can enlarge its transfer buffer during the move. The
request therefore keeps the largest module and that buffer growth inside the
CPU headroom and the remaining encoder residency. An encoder that exposes no
module sizes is left in place.

With `cudaMallocAsync`, when the confirmed physical deficit reaches the
entire remaining idle encoder size and the host has room for that size plus
the module and transfer margins, Core unloads the idle encoder completely.
The receipt then includes `full_offload=True`. The next text encoding may
need a full reload. Active modules and their clones stay protected.

The offloaded weights first return to PyTorch's allocator. Blocks of that size
cannot hold a larger activation, and a driver that overcommits does not make
PyTorch release them. VDN therefore trims the allocator once after a move. The
offload may also synchronize mapped weights and can increase the next
conditioning cost. Core may page-lock offloaded weights within its own pinning
limits.

An error inside the offload can leave a layer split across two devices, with
Core still reporting the original residency. VDN then detaches the encoder,
which restores a loadable state at the cost of a complete reload, reports
`offload_error` and continues with sampling. If detaching fails too, the error
propagates. The policy never retries an unconfirmed physical deficit. The
independent Core target must still pass. A reported physical shortfall remains
a risk even when `target_met=True`.

The admission receipt includes `estimate_bytes`, `inference_bytes`,
`physical_ms` and a physical check status with supported byte counters.
`requested` and `moved` describe the extra offload, separately from
Core eviction passes. The `before` and `after` samples show whether recovered
bytes are free on the device, reusable in the allocator or held in split blocks. With lifecycle tracing enabled, a pre-trim sample also
shows which counters changed during a cache trim.

## Receipts

At custom-node import, `sampling admission source policy=measured_workspace_v5`
reports the loaded `vdn_h3.hybrid` module path and the importing package path.
These are loaded-module paths, not a Git revision or a hash of files on disk.
If another package imported an older `vdn_h3` first, `policy=unversioned` and
the actual module path expose that shared-import case without assuming its cause.
Applying VDN emits `sampling admission installed`, including the policy,
retained-buffer setting and the branch's actual `fast_kernels` flag. Import
provenance alone does not establish that the current MODEL uses this wrapper;
the installation and sampling receipts provide that separate evidence.

The `sampling preparation` receipt reports `prepare_elapsed_ms` and `success`
for delegated Core/wrapper preparation. Successful retained CUDA preparation
then emits `sampling admission policy=measured_workspace_v5`, including the stage,
requested and available MiB, whether eviction was requested, protected counts,
full-unload names/count, `eviction_passes`, `target_met`, `scratch_reclaim`,
 `reclaim_elapsed_ms`, `scratch_cache_trimmed` and `eviction_elapsed_ms`.

The two host wall-time intervals do not overlap and add no explicit CUDA
synchronization. They exclude earlier text encoding and later model evaluation.
`unloaded=0` can describe a partial unload; use `eviction_requested` and the free
memory fields to interpret it. A zero protected-H3 count is not itself an error.

The memory target cannot guarantee that arbitrary external kernels or concurrent
device users fit. Model residency can still change through Core's own memory
policy or other nodes. This admission policy changes no attention, denoising,
transfer, history or VDN buffer-release arithmetic.

Structural tests cover sufficient headroom, finite pressure, actual Core partial
eviction, bounded shortfall reconciliation and cleanup on an unmet target,
changed patch UUIDs, required additional/backing models, device/dead
reference exclusion, original argument/result identity and failure propagation.
Tests cover idle-pool reclaim before model eviction and safe fallback when the
pool is actively leased. Runtime timings and output comparison are still
required to qualify a speed or generated-quality change.

## Adapter activation workspace

In inference, a VDN low-rank post-forward hook adds the module output into its
newly allocated projection delta when both are ordinary tensors with identical
shape, dtype and strides. This avoids a third output-sized allocation while
preserving the module output, including aliases retained by earlier hooks or
the caller. The factors and bias cached at injection remain read-only.

Gradient-enabled calls, tensor subclasses, differing layouts, dtype promotion,
broadcast outputs and bias-only hooks retain out-of-place addition. Bias-only
hooks cannot reuse the delta because that tensor belongs to the factor cache.
Projection math, compiled factor scaling, strengths and hook order are unchanged.
This local storage correction does not make admission a worst-case peak bound.

## Patcher application

Apply any prerequisite overlays in dependency order before the admission
overlay. Use the VDN repository card's **Update** action to rebuild the
enabled overlay stack, then restart ComfyUI. Refreshing installation details,
previewing an update or refreshing checkpoint history does not apply the stack.
The current Patcher source fetches each enabled PR head, validates its captured
declared-base snapshot and applies that PR's delta in the stored order.

The startup source receipt can be checked before queuing a generation. If it is
missing or unversioned, or points at another package, keep the Patcher Update
operation log and startup log for source diagnosis. A full sampling run is not
needed merely to establish import provenance. Successful retained CUDA sampling
must still publish `sampling admission policy=measured_workspace_v5`.

Before a measurement exists, packed H3 sampling with Spectrum VRAM history adds
the history slots that the sampler's steps can fill, up to the configured limit. The receipt reports this addition
as `history_bytes`. Each entry contains the padded target video patch rows
and both audio channels at the model hidden width and dtype. If current
latent shapes are unavailable or differ in packed length, the estimate uses
the largest input elements per row and may underestimate padding or audio.
Probe stages and system RAM history add zero. A solver with several model
evaluations per step can fill more slots. This estimate never increases mandatory Core admission
or overrides the encoder and host limits.

Native grouped inference can share the packed value slice when RoPE keeps
the packed query and key slices live. A v4 provider opts in with
`_vdn_readonly_strided_value_v1 = True`. The provider must accept a strided
value tensor with shared storage, read it synchronously and never mutate or
retain it. A preprocessing hook disables sharing. Separate QKV producers
continue to supply independent carriers. Temporary RoPE views are released
before the output projection.
