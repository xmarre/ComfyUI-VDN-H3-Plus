# Changelog

## Unreleased

- Stop counting idle pool blocks as available for a stage size that has not run yet, and scale the measured pool growth to that size. The first larger stage could otherwise exceed device memory. Use Core's Windows reserve for the device-wide check under WSL.

- Keep the originals of VDN's patched fused INT8 `fc2` weights in host memory. With `--highvram` they occupied the GPU a second time.

- Include the pool growth of a measured stage in the device-wide check. Live tensors alone understated the physical need, so sampling could exceed device memory.

- Allow Core to fully offload an idle H3 text encoder when the async allocator faces a physical deficit at least as large as its remaining weights and host headroom permits.

- Release native RoPE views before output projection and reuse packed V with read-only grouped providers.

- Size sampling admission, including Core's own model eviction, from the measured live tensors of completed stages, or from the estimate for the current resolution, length and steps. Remove the fixed 10 GiB allowance from both the allocator target and the device-wide check. The check then runs by default; `VDN_PHYSICAL_ADMISSION=0` disables it.

- Add an optional device-wide workspace check for retained CUDA sampling, enabled with `VDN_PHYSICAL_ADMISSION=1`. A confirmed shortfall can trigger one partial offload of an idle H3 text encoder.

## v1.5.11 — 2026-10-21

- Merge #46: batch native frame statistics over independent frame runs to reduce transient high-grid memory use; mathematical equivalence is per frame, but GPU floating-point results are not guaranteed bitwise-identical.
- Merge #47: bound large post-forward adapter projections with output-ownership qualification, rank-workspace reuse, direct in-place addmm on private 2-D linear outputs, and best-effort OOM diagnostics. Unsupported calls preserve the previous functional path.
- Related compatible releases: H3 Continuum Plus v3.5.0 and Flow-Aligned Regenerate v0.3.15. Trained-GPU numerical/visual and speed qualification remains partial.

## v1.5.10 — 2026-10-17

- Integrate VDN PR #41 (bounded admission scratch reclaim), #42 (scoped grouped Sol K/V and QKV lifetime), #43 (CUDA stream-owned scratch), and #44 (BF16 fused temporal candidate with canary and eager fallback).
- Document the full 550/550 learned-readout workload and the difference from selectively suppressed Core MSA/BSA benchmarks. End-to-end GPU ON/OFF speedup and full-tensor BF16 parity for #44 remain unverified.


## v1.5.9 — 2026-10-08

- Equal-grid partitions route every local query group through the selected
  backend's native selection and keep only the native conditioning sink.
  Mixed-grid partitions keep the dense prefix and boundary-group policy. The
  bridge advertises `_vdn_partitioned_uniform_query_policy`.
- Physical partitioned sequences can dispatch through the optional
  `vdn_partitioned_attention_provider_v1` hook (provider API 1), independently
  of Sol ownership. Clients without the hook retain Sol dispatch.
- Flow's domain-uniform hidden streams derive their window layout from the
  stream's equal-grid contract (`_vdn_partitioned_domain_stream_api = 1`).
  `VDNLayout` moves to `vdn_h3.window` and remains importable from
  `vdn_h3.hybrid`.
- The partitioned softmax diagnostic accepts `target_query_sink_measure`.
- Mixed-grid partitions read the learned linear complement before in-place
  RoPE instead of retaining raw video Q/K/V through softmax.
- The AIMDO model-compiler guard now takes effect. It was a DIFFUSION_MODEL
  wrapper, but the native MiniMax-H3 forward decides whether to record a malloc
  graph, and opens it, before its DIFFUSION_MODEL wrappers run, and nothing in
  the forward reads the setting again. The guard therefore never prevented
  recording. It is now an APPLY_MODEL wrapper registered by Apply on the
  patched model, so the compiler is off when the forward makes that decision
  and is restored after each model evaluation. On builds with dynamic VRAM and
  the compiler enabled, VDN forwards now run without a recorded allocation
  graph. A user-supplied `--disable-comfy-compiler` is never changed.
- The import-time wrapper around `vdn_h3.hybrid.make_layout_wrapper` is removed.

## v1.5.8 — 2026-10-06

- The partitioned exact-prefix contract may declare `native_carrier_grid="target"`
  with `native_carrier_rows_per_frame`. The native (pre-partition) sequence is
  then the uniform target grid while the partition presented to VDN keeps its
  `[target-grid head | source-grid tail]` layout. VDN validates its native layout
  against the declared carrier. Contracts without the field keep the reduced-grid
  carrier, and their contracts and semantic digests are unchanged. The bridged
  forward advertises the accepted carriers in
  `_vdn_partitioned_native_carrier_grids`.
- Optional native carrier row counts require an explicit target carrier and
  integer values in the Flow and external-sequence contracts. Undeclared or
  non-integer counts are rejected before attention execution.

## v1.5.7 and earlier

- Partitioned exact-prefix attention keeps the first generated local-query group
  dense. This preserves one attention operator across the carried/generated
  boundary while later generated groups retain native sparse Sol routing. The
  boundary group uses the existing gathered Q/K/V domain and prefix measure and
  adds no model evaluations.
- Retained sampling prepares required models through Core before reserving
  finite scratch headroom. Sufficient memory preserves unrelated resident
  models; pressure uses Core's eviction policy while protecting prepared models
  and their patch backings. The existing automatic 10 GiB scratch allowance is
  shared with admission and added to Core's sampling estimate.
- Preparation and admission receipts report separate timings, the finite memory
  target, available memory, protected models and full unloads. Partial unloads
  remain under Core's control.
- Admission checks the observed free memory after eviction, retries one remaining
  shortfall after partial recovery, and fails before sampling if the finite
  target remains unmet. Receipts expose the pass count and target result.
- Partitioned attention releases QKV storage and softmax temporaries after their
  last use, before weight prefetch and learned-linear workspace allocation.
- Startup reports the loaded admission module and package paths. Applying VDN
  reports the installed policy, retained-buffer setting and actual fast-kernel
  flag, so an outdated checkout or shared Python import can be identified before
  measuring a complete generation.
