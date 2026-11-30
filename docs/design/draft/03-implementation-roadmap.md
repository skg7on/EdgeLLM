# EdgeLLM Runtime — Implementation roadmap and acceptance gates

**RFC 0.2 | 2026-11-29 | Planning estimate, not a commitment**

This summary is expanded by the executable engineering backlog in `implementation/`. The detailed milestone plans govern implementation and acceptance. Architecture RFC 0.2 §14 defines ownership, transaction, memory and ABI contracts.

## 1. Delivery strategy

A proposed 16-week program for 2–3 experienced C++/accelerator engineers, assuming access to an Apple M5/M5 Pro MacBook, ARM64 Linux CI or hardware, and familiarity with transformer inference and Metal. One engineer may need substantially longer. The first release is a correctness-first embedded inference engine. Production NPU portability requires a real second vendor device/SDK, not just mock success. Direct paged Metal/MLX interoperability is the primary technical uncertainty and may extend the schedule; gate it rather than block dense inference delivery.

| Milestone | Proposed weeks | Deliverable | Dependency |
|---|---:|---|---|
| M0 | 1 | Build/MLX API spike, spec lock and baseline | Hardware, model revisions |
| M1 | 2–4 | Native single-request C++ inference | M0 |
| M2 | 5–6 | Portable engine and memory-budgeted scheduler | M1; CPU/mock can run in parallel |
| M3 | 7–8 | Continuous batching and chunked prefill | M2 |
| M4 | 9–11 | Conditional physical paged KV + radix sharing | M3; M0 interop spike |
| M5 | 12–13 | Async/quantized kernel optimization | M3, M4 optional |
| M6 | 14–15 | Plugin conformance and optional speculation | M2, M5 |
| M7 | 16 | Release and soak / benchmark report | Required M0–M6 gates; M4 optional |

```mermaid
gantt
    title Proposed 16-week engineering sequence
    dateFormat YYYY-MM-DD
    axisFormat %b %d
    section Foundation
    M0 API spike and baseline :m0, 2026-11-30, 7d
    M1 Native inference :m1, after m0, 21d
    M2 Engine and governor :m2, after m1, 14d
    section Core performance
    M3 Batching and prefill :m3, after m2, 14d
    M4 Paged KV and radix :m4, after m3, 21d
    M5 Async and kernel tuning :m5, 2027-02-15, 14d
    section Delivery
    M6 Plugin and speculation :m6, after m5, 14d
    M7 Release qualification :m7, after m6, 7d
```

The chart uses an illustrative Monday start (2026-11-30); it is not an assigned deadline. M4 direct paging is a conditional gate for the paging feature, not a prerequisite to ship a labeled dense-only v0.1.

## 2. Milestone work packages

### M0 — Architecture lock and feasibility spike (week 1)

- Record exact M5 SKU, GPU cores, RAM, OS/Xcode/Metal SDK, power profile. Pin MLX C++ and MLX-LM versions/commits and model artifact hashes.
- Build a C++20 executable linked to native MLX, including metallib distribution. Prove quantized matmul, fast RoPE/SDPA, safe eval/async_eval boundaries, memory telemetry and teardown.
- Export approved Qwen2.5-1.5B/Qwen3-4B model/tokenizer, golden tensors and prompt fixtures; collect MLX-LM benchmark for fixed input/output token lengths.
- Spike direct physical page write and read with documented custom MLX extension; examine ownership/aliasing and synchronization. If external Metal arena required, validate interop or mark unsupported. Do not claim successful paging from a contiguous gather.
- Freeze ADRs: core/backend separation, C ABI, model/state types, memory policy and test harness. Establish CMake/CI on macOS ARM64 and Linux ARM64 (native runner preferred; emulation not performance evidence).

**Exit:** reproducible C++ GPU smoke test, source/SDK lockfile, baseline CSV/JSON, capability matrix, documented direct-paging feasibility/risk. No performance claim yet.

### M1 — Single-request native inference (weeks 2–4)

- Implement manifest/weight loading, approved tokenizer adapter or token-ID API, native Qwen2.5 decoder; Qwen3 Q/K norms and head/mask semantics next.
- Implement native affine 4-bit weight loading and quantized GEMM/matvec; BF16/FP16 KV, greedy then CPU reference sampling, EOS/stop, streaming CLI.
- Implement contiguous KV cache with bounded growth, avoid per-layer host sync, measure loading and evaluation peak. Add layer-level logits golden tests.
- Integrate Qwen3-4B and 8B when memory allows, without adding more architecture families until parity.

**Exit:** correct greedy fixtures and layer tolerances against pinned MLX-LM; batch 1 prefill and decode >=90% of matched MLX-LM throughput on selected supported configurations (proposed initial gate; diagnose failures). No Python in runtime; explicit failure for unsupported model formats or OOM. Report actual memory and latency.

### M2 — Lightweight engine core (weeks 5–6)

- Implement request slots/generation IDs, bounded ingress/completion/output, cancellation, deadlines, move-only leases and deterministic event loop.
- Implement backend registry/capability descriptors, static registration, C++ adapter and initial versioned C ABI; CPU reference tiny decoder and mock cost/event backend.
- Add logical allocation/reservation transaction, memory budget governor, model load budget and memory pressure policy. Keep dense physical state separate; no prefix-sharing false claims.
- Build same core on Linux ARM64 without MLX/Metal/Python. Unit/property tests and sanitizers for CPU/mock.

**Exit:** cancel/drain without use-after-free; 100k randomized mock lifecycle events with zero invariant failures; rejection under oversubscription; no unbounded growth in bounded queues; all required conformance tests pass. CPU reference is correctness-oriented, not a fast production CPU backend.

### M3 — Dynamic batching and chunked prefill (weeks 7–8)

- Implement unified token progress and deterministic scheduling. Separate compatible decode/prefill groups unless true mixed execution supported.
- Implement dense compatible batching, variable lengths/masks, chunk candidates 128/256/512/1024, prefix placeholders and queue fairness/aging.
- Benchmark batch 1/2/4/8, varying contexts and prompt bursts. Calibrate cost model and choose prefill quota/ITL budget. Measure padding waste and copies.
- Add request trace and replay, prefix/eviction metric placeholders, optional server streaming via bounded queues.

**Exit:** batched/chunked outputs match individual/full prefill; no starvation under controlled workload; measurable decode tail-latency improvement with chunking under mixed arrivals versus whole-prefill baseline (target >=20% P95 ITL reduction, if workload supports it); no >5% batch-1 regression from M1 after controlling conditions. If dense batching increases memory/time, restrict admitted shape groups rather than hiding fallback.

### M4 — Physical paged KV and radix prefix reuse (weeks 9–11)

- Implement physical pages/slot mapping through validated MLX extension or native Metal arena. Paged decode uses direct page-table addressing, no full-context KV gather; maintain dense reference path.
- Implement compressed page-aligned radix trie, namespace isolation, immutable published pages, reference counting, leaf eviction, exact-hit logits replay, private partial tails and generation-safe handles.
- Validate non-contiguous pages, chunk masks, GQA, long context, forked prefixes, cancellation, failure and page recycling. Profile page-write/gather traffic and allocator behavior.
- Benchmark page size and split-KV thresholds. Tune prefix-aware scheduling with aging. Add optional dense snapshot prefix reuse only if safe and budgeted.

**Feature exit:** all cache tests pass; trace confirms direct physical paged decode with no O(context) reconstruction; cached vs uncached output parity; unique pages for shared prefixes match formula (plus measured metadata); warm shared-prefix TTFT at least 30% lower than cold path on a declared >=75%-reusable long-prompt fixture (proposed target); paged decode >=90% dense baseline batch-1 on nominated context sizes or keep feature experimental. If interop fails, ship dense-only with an explicit capability flag and document the blocker; do not label it PagedAttention.

### M5 — Execution/runtime optimization (weeks 12–13)

- Reuse persistent request/batch buffers. Minimize CPU-side allocations and full-logits reads. Introduce device sampler if supported.
- Overlap scheduling with backend work under one-in-flight or bounded two-plan model; preserve dependency, cancellation and memory semantics. Compare actual CPU/GPU timeline with serial path.
- Profile quantized matvec vs GEMM, SDPA vs paged attention, shape specialization, graph compilation/cache and M5 GPU neural accelerator selection. Only develop custom fused RoPE/page-write or GEMM when evidence identifies bottleneck.
- Optional 8-bit/4-bit KV compression experiment: explicit layout/capability, numerical evaluation, scale overhead and speed benefit. Do not silently change cache precision.

**Exit:** final batch-1 target >=100% matched MLX-LM baseline throughput in designated 4-bit configurations, or document shortfall and bottleneck; high-load improvement target >=1.15x SLO-goodput on a predeclared shared-prefix/concurrent trace versus matched MLX-LM serving/batching setup (not against single-request CLI); warmup, peak memory, thermal, quality and P95/P99 reported. These are aspirational gates, not measured achievements. Accept optimizations only after statistically repeatable improvement with no correctness regression.

### M6 — Backend SDK and optional speculation (weeks 14–15)

- Finalize versioned C ABI typed descriptors, dynamic/static self-registration example and vendor SDK integration guide. Verify a mock shared library on both OSs; test unsupported capability/failure paths.
- CPU backend tiny-model parity and optionally NEON quantized kernel prototype. Vendor NPU graph-only example uses fixed prefill/decode profiles with opaque state; no true NPU performance claims until real hardware.
- Optional n-gram greedy speculation, transactional tentative state and verify/rollback. Exact stochastic spec sampling is a separate gate; default off. Tune based on acceptance and queue pressure.

**Exit:** separate backend builds without source changes to scheduler/state policy; all mandatory ABI conformance cases pass; unknown version and unsupported feature reject cleanly. Speculation ships only if parity and measured gain on target workload; otherwise disabled. Real second-vendor NPU is follow-on milestone M8 when SDK/hardware exists.

### M7 — Release qualification (week 16)

- Run benchmark matrix on target SKU, compare pinned MLX-LM and optionally llama.cpp (note quant format differences). Run 24h target soak with churn, cancellation, memory pressure and thermal monitoring.
- Validate process footprint, no growing unreleased live objects, graceful pressure, zero crashes or corruption in soak. Separate allocator cache retained bytes from leaks. Verify shutdown, reload and plugin lifecycle.
- Deliver installable native library/CLI, model support matrix, optional server, reproducible configs, performance report, third-party licenses, ADRs and API docs.

**Exit:** required correctness, budget, portability and reliability gates pass; all optional features labeled stable/experimental/unsupported; performance misses explicitly documented rather than represented as success. Stable feature set may be dense-only if M4 fails. Publish v0.1 tag only after mandatory gates.

## 3. Benchmark and acceptance matrix

All results below are targets or measurements to collect, not benchmark results. Freeze baseline/model/config before tuning. Measure identical MLX checkpoint bits/group/scale layout and KV precision, same prompt tokens, fixed output length, sampling, cache state and concurrency. MLX-LM batch/server baseline is used for concurrent workloads. Record exact tool versions, M5 SKU/RAM, OS, power/thermal condition, warmup, repetitions, median and tails. Separate cold load/compile from warm execution.

| Scenario | Input/output | Active sessions | Primary metrics |
|---|---|---:|---|
| Interactive | 512/128, 2K/256 | 1 | TTFT, decode tok/s, footprint |
| Multi-session | 1K/256, 4K/256 | 2/4/8 | Aggregate tok/s, ITL P95/P99, goodput |
| Long context | 8K/128, 16K/128 if admitted | 1/2/4 | KV capacity, bandwidth, TTFT |
| Prefix reuse | 4K or 8K prefix with 75%+ reuse | 2/4/8 | unique pages, warm TTFT, hit tokens |
| Mixed arrivals | short decode plus long prefill bursts | 2/4/8 | P95 ITL, TTFT, fairness |
| Pressure | progressively lower app cap, cancel/re-admit | varying | rejects, eviction, replay, footprint, swap |
| Speculation | fixed generation fixtures, low/high acceptance | 1/4 | committed tokens/verify, parity, latency |

Proposed default acceptance metrics: M1 >=90% matched baseline throughput; final target >=100% batch-1, >=1.15x SLO goodput on a declared concurrent/prefix trace; scheduler+metadata CPU cost target <10% of iteration critical time on selected workload (measure separately at tiny batch); memory budget no unaccounted growth beyond explicitly reserved safety margin; zero stale page access, use-after-free, corruption, deadlock in tests. Goodput counts requests meeting chosen TTFT/ITL thresholds; thresholds should be chosen from M0 workload/baseline and frozen before M5, not tuned after results. If OS allocations cannot be strictly bounded, distinguish internal reservation hard limit from measured process footprint threshold and reject admission on pressure. Avoid claiming absolute system memory guarantees on macOS.

## 4. Workstream ownership and parallelization

| Stream | Suggested owner | Outputs |
|---|---|---|
| A — Runtime core | C++ systems engineer | ABI, engine, scheduler, memory, tests |
| B — Model/backend | MLX/Metal engineer | model port, native kernels, physical state, profiling |
| C — Validation/performance | Shared or third engineer | oracle fixtures, CPU/mock, trace/benchmark, CI |

With two engineers, divide A/B and share C; prioritize M0/M1 and conformance rather than advanced kernels. Hold weekly integration demos and use short ADRs for architecture changes. Every PR must include a test, feature gate if risky, memory/ownership implications and performance evidence if claiming a speedup. Do not parallelize unvalidated ABI and device memory design blindly.

## 5. Risks, dependencies and mitigation

| Risk | Severity | Mitigation / decision trigger |
|---|---|---|
| MLX stable physical paged buffer interop | High | M0 prototype; M4 gate; dense fallback |
| Lazy graph retains intermediate state | High | explicit eval roots, profile allocations, cap compile cache |
| Unified memory pressure/thermal throttling | High | reserve headroom, pressure-aware admission, record thermal state |
| Quantized checkpoint format mismatch | High | manifest validation, same-format oracle, reject unknown layouts |
| C++ tokenizer incompatibility | High | token-ID API first, pinned offline oracle, multilingual golden fixtures |
| Async cancel and buffer reuse | High | generation IDs, event leases, randomized test/fault injection |
| Opaque vendor SDK fixed shapes | High | capability negotiation, compile profiles, no paging assumption |
| Portability versus over-abstraction | Medium | two-level backend contract: model plan + optional native primitives |
| Premature custom kernel effort | Medium | profile-first, native MLX baseline, time-box experiments |
| Vendor hardware not specified | High | M8 gated on SDK, device, memory and operator support; no invented estimates |

## 6. Follow-on roadmap (after v0.1)

- **M8: real second NPU integration** — select concrete NPU and SDK; measure memory hierarchy, supported low-bit arithmetic, compiler shapes, DMA and cache semantics; port one model; conformance and performance report. Duration depends on vendor SDK/hardware and is not estimated without evidence.
- **M9: ARM CPU optimized backend** — NEON/SVE2 feature detection, packed quantized matvec/GEMM, cache blocking and threading; use CPU reference parity and llama.cpp baseline; avoid unsupported instruction dispatch.
- **M10: advanced model state** — SWA, hybrid SSM/MLA, MoE, LoRA and exact speculative stochastic verification as use cases justify; state group interfaces and new memory layouts require conformance.
- **M11: edge distributed inference** — only if required; topology-aware request placement, explicit state transfer, remote backend and resource-aware parallelism. Do not import datacenter TP/EP/P-D complexity into v0.1.

## 7. First sprint definition of done

Repository skeleton, reproducible C++20 MLX build, locked dependencies, 4-bit matmul and SDPA smoke tests, baseline bench script, one tiny decoder golden fixture, mock ABI schema, memory telemetry experiment, paged extension feasibility ADR, and prioritized issue backlog. The first sprint must answer whether native MLX APIs support the intended design and which parts require custom Metal. No speculative performance claims.

Reference source links: [MLX C++ build](https://ml-explore.github.io/mlx/build/html/install.html), [MLX-LM](https://github.com/ml-explore/mlx-lm), [MLX-LM releases](https://github.com/ml-explore/mlx-lm/releases), [MLX memory header](https://github.com/ml-explore/mlx/blob/main/mlx/memory.h), [MLX custom extensions](https://ml-explore.github.io/mlx/build/html/dev/extensions.html), [Apple M5 neural accelerators](https://machinelearning.apple.com/research/exploring-llms-mlx-m5), [vLLM V1](https://docs.vllm.ai/en/stable/usage/v1_guide/), [SGLang paper](https://arxiv.org/abs/2312.07104). See detailed architecture for contracts and source anchors.


## 8. Detailed implementation plan index (RFC 0.2)

| Document | Work packages | Main output |
|---|---:|---|
| [Execution guide](implementation/00-execution-guide.md) | Shared | Evidence schema, test conventions, definition of done, benchmark contract |
| [M0](implementation/M0-feasibility.md) | 6 | API spikes, dependency lock, golden and baseline, paging decision |
| [M1](implementation/M1-native-inference.md) | 7 | Native model loading and inference, dense KV, CLI |
| [M2](implementation/M2-engine-memory.md) | 6 | Request lifecycle, typed ABI, reservations, mock and portability |
| [M3](implementation/M3-scheduler-batching.md) | 6 | Token scheduler, dense batching, chunking and cost calibration |
| [M4](implementation/M4-paged-radix.md) | 6 | Page leases, radix trie, direct Metal paging and feature gate |
| [M5](implementation/M5-performance-runtime.md) | 6 | Profiling, buffers, async overlap, sampling, kernels and qualification |
| [M6](implementation/M6-backend-sdk.md) | 5 | ABI freeze, external plugin, graph-only example, conformance, optional speculation |
| [M7](implementation/M7-release-qualification.md) | 6 | Release matrix, regression, soak, benchmark, packaging and decision |

**48 work packages**. Each has proposed implementation targets, steps, predecessor ordering, acceptance test IDs and evidence requirements. The 16-week estimate has not been validated against real implementation velocity; prioritize mandatory dense runtime and SDK. M4 research may run in parallel with M5 dense optimization or be deferred. A release cannot pass mandatory correctness/ownership/portability/soak gates on unexecuted tests. Performance deviations require explicit documented approval, not a false PASS.
