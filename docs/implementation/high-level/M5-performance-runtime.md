# M5 — Profile-directed runtime and kernel optimization

**Weeks 12–13 | Required qualification; optimizations individually gated | Depends M3, optional M4 | A runtime, B kernels, C perf**

Goal: achieve useful single-user and multi-session performance on M5 within the configured memory envelope. Keep native MLX paths; optimize only measured bottlenecks. First produce a baseline waterfall; then apply one optimization at a time. M4 experiments do not change dense baseline acceptance.

## M5.01 — Critical-path measurement and optimization backlog (C/B; M3)

**Targets:** `tools/bench/{profile,compare}.py`, `src/telemetry/step_metrics.cpp`, `artifacts/M5/bottlenecks.md`.

Instrument ingress, queue, plan, metadata preparation, reserve, backend submit, eval/sync, sampling, output and completion. Use macOS Instruments/Metal System Trace or supported GPU capture; correlate batch ID with device timeline. Collect CPU allocation counts, copy bytes, MLX active/cache/peak, process footprint, thermal state; separate observed GPU time from wall wait. Profile B=1 and B=4/8, short and long context, cold/warm cache, quantized formats. Classify dominant bottleneck (host idle gaps, weight bandwidth, attention bandwidth, cache copy, padding, GEMM, sampling, compile). Calculate approximate roofline from measured bandwidth/compute and known tensor sizes, not theoretical peak as achieved. Rank by critical-path share and implementation risk; select two or three high-impact changes. Freeze A/B experiment plan before changes.

**T-M5-01:** matched baseline reproduces within recorded variance; timeline accounts for visible critical path and identifies unknown gaps; raw traces and metric definitions attached. No generic claim of GPU neural accelerator usage without evidence.

## M5.02 — Persistent request/batch buffers (A/B; M5.01)

**Targets:** `src/execution/{batch_buffer,slot_map}.cpp`, `backends/mlx/runtime/batch_buffers.cpp`.

Stable slot table indexed by request generation; persistent bounded arrays for packed input, positions, lengths, offsets, physical tables and output rows. Use per-plan arena (`std::pmr` with bounded upstream or fixed capacity); metadata reused only after associated fence. Avoid per-step vector reallocation and full table reconstruction where safe; maintain dirty ranges and measured metadata copies. Use contiguous structures-of-arrays if profile shows benefit. Eliminate unnecessary full-vocab/prompt logits transfer and repeated conversion. Backend may gather slot state on device but no unsupported assumption about MLX aliasing. Track capacity and pool allocation in governor. Baseline feature flag for A/B.

**T-M5-02:** repeated joins/leaves, stale generation and buffer reuse under delayed fence, capacity limit and fallback; profile allocations per warm iteration, copy bytes and CPU metadata time; target reduction in selected bottleneck without additional unaccounted footprint or correctness changes.

## M5.03 — Asynchronous execution and bounded overlap (A/B; M2.03, M5.02)

**Targets:** `src/runtime/pipeline.cpp`, `src/execution/plan_epoch.cpp`, `backends/mlx/runtime/async_executor.cpp`.

Phase A: scheduler processes ingress, cancellation, independent admission candidates while backend owner materializes current batch; only one command in flight. Phase B: optional prepare of independent next batch or metadata skeleton; reserve scratch and leases before submission; do not assume next token before prior sampling completes. Actual submit allowed only when all token/state dependencies resolved. For same sequence, device-side dependency chain only if backend explicitly guarantees supported semantics and no speculative output; otherwise wait for completion. Cap one executing plus one prepared plan, then test bounded two in-flight for disjoint state only if supported. Completion ordering may differ across independent requests; use epoch and generation. Do not hold mutable state view across async boundary. Wake through condition variable/event, no hot spin. Ensure `async_eval` enqueue return isn't used as completion. On cancellation release prepared plan immediately if never submitted; in-flight lease waits actual fence. Track peak overlap scratch, compare CPU/GPU timeline.

**T-M5-03:** compare serial and overlap traces; dependency hazard, cancel prepared/submitted, out-of-order independent completions, full queue, device lost and shutdown; no early release; confirm overlap visually or via timestamp evidence. Enable only if latency/goodput benefit outside variance and memory cap maintained. If no reliable fine-grained completion, conservative worker path remains stable.

## M5.04 — Device sampling and graph/shape specialization (B; M5.01–02)

**Targets:** `backends/mlx/model/sampling.cpp`, `backends/mlx/runtime/plan_cache.cpp`.

Greedy device argmax first, compare tie semantics (smallest ID) and invalid logits handling; return token IDs instead of V floats. Temperature/top-k/top-p device sampler optional only if exact processing order, RNG and numerical semantics validated; otherwise CPU reference. Per-request RNG independent of batch ordering; if changing RNG algorithm, document reproducibility scope. Evaluate MLX `compile` support at pinned commit and shape specialization for stable decode batch buckets; explicit warmup, cache key model/dtype/layout/shape/mode, cap count and resident bytes, evict only no in-flight references. Dynamic shape fallback logged, no hidden precision change. MLX compile is not assumed CUDA Graph. Test shape changes and compile failure graceful fallback, no per-step JIT churn.

**T-M5-04:** greedy parity including tie, invalid logits; stochastic distribution tests if enabled; measure readback bytes and CPU waits; graph cache cap, fallback and recompile count; benchmark warm and cold separately. No persistent device sampling default without conformance.

## M5.05 — Kernel optimization experiments (B/C; M5.01)

**Targets:** `backends/mlx/kernels/`, `tools/bench/microbench.cpp`, `configs/kernel_profiles/`.

Benchmark native quantized matvec vs GEMM for M=1,2,4,8,16,32,128,256 and real K/N; affine bit/group/dtype exactly same. Inspect selected Metal kernels and relevant M5 TensorOps/MPP path if supported. Measure SDPA vs direct paged (if M4 passed), split-KV threshold, page size, mask overhead and dispatch count. Test fusion of RoPE+page-write or residual/norm/activation only when critical-path savings justify complexity. Candidate custom kernel constraints: no full dequantization into HBM, vectorized coalesced loads, bounded threadgroup scratch, explicit guard and FP32 accumulation when needed. For older Apple GPU/OS gate by capability; retain native MLX fallback. Optional 8/4-bit KV: define group size, scale/zero layout, tail padding, dequant in attention, actual memory with metadata; validate on fixed corpus using logits/quality metrics agreed before experiment. No silent KV precision change.

**T-M5-05:** independent numeric comparisons for each shape and dtype, guard tests and memory profile; raw microbench and end-to-end A/B; accept only repeatable positive end-to-end improvement or meaningful measured capacity/quality tradeoff. KV quantization experimental unless quality and memory benefit documented.

## M5.06 — Policy calibration and matched qualification (A/C; M5.02–05)

Retune cost tables on selected stable implementation, update profile digests, freeze configuration. Run paired A/B on M0 profiles, including cold/warm, low and high concurrency, mixed arrivals, memory-limited scenarios. Report both dense and paged separately; compare same cache availability and model precision. Batch-1 target ≥100% matched MLX-LM decode and report prefill separately; concurrent target ≥1.15× SLO goodput against equivalent MLX-LM batch/server setup on predefined shared-prefix trace. Scheduler + metadata CPU target <10% of iteration critical path on nominated profile; disclose measurement formula and exceptions. Report p50/p95/p99, rejection rates, accepted outputs, memory, thermal and confidence/spread. If concurrent baseline unavailable, label comparison NOT_RUN and do not claim 1.15×. If targets missed, identify root bottleneck and prioritize corrective work; do not adjust thresholds post hoc.

### Gate M5

Required: correctness and resource regressions absent, matched baseline evidence, each enabled optimization independently justified, full feature flags and rollback path. Performance targets are proposed; release owner must explicitly approve documented deviations rather than mark them passed. Experimental features default off. Deliver traces, benchmark results, capability/profile tables and bottleneck-to-optimization mapping.
