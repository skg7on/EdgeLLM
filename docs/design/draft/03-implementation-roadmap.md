# EdgeLLM Runtime — Implementation roadmap and acceptance gates

**RFC 0.3 | 2026-12-06 | Profile-based delivery**

The [detailed milestone plans](../../implementation/detailed/README.md) govern implementation and acceptance. [Architecture §14](02-detailed-architecture.md#14-rfc-02-implementation-contracts-normative-design) defines the execution and product contracts.

## 1. Delivery strategy

EdgeLLM targets ARM64 embedding and memory-bounded serving, starting on Apple M5. Ship by evidence on each model and hardware tier. The [M1 rollup](../../../artifacts/M1/gate.json) predates the native text requirements. [M1.09 and M1.10](../../implementation/detailed/M1-native-inference.md#m109--native-qwen25-text-generation) add separate acceptance tests for the two real checkpoints.

| Delivery order | Scope | Required milestone evidence |
|---|---|---|
| Native generation | Native MLX text and token IDs from local checkpoints | M0, M1.09 Qwen2.5 and independent M1.10 Qwen3-4B qualification |
| `dense-stable` | Embedded library, dense single-sequence inference, bounded lifecycle and memory | Native generation, M2, batch-1 M5, M7 for the embedded profile |
| `serve-stable` | Compatible batching, chunked prefill, local streaming API, metrics and predictable overload | Dense gates, M3, concurrent M5, M7 for the service package |
| `paged-stable` | Direct paged decode and exact isolated prefix reuse | Serving gates, M4, paged M5, M7 for the paged profile |

M5 is profile-directed and starts on the dense path as soon as M1/M2 supply a measurable candidate. M7 runs per candidate and profile. M6 backend SDK and optional speculation use separate gates. Start M4 bridge measurements once real-model dense generation is available, ahead of committing to the full paged integration. The earlier 16-week estimate was an initial staffing assumption. Use the profile exits to sequence delivery.

## 2. Milestone work packages

### M0 — Architecture lock and feasibility spike (week 1)

- Record exact M5 SKU, GPU cores, RAM, OS/Xcode/Metal SDK, power profile. Pin MLX C++ and MLX-LM versions/commits and model artifact hashes.
- Build a C++20 executable linked to native MLX, including metallib distribution. Prove quantized matmul, fast RoPE/SDPA, safe eval/async_eval boundaries, memory telemetry and teardown.
- Export approved Qwen2.5-1.5B/Qwen3-4B model/tokenizer, golden tensors and prompt fixtures; collect MLX-LM benchmark for fixed input/output token lengths.
- Spike direct physical page write and read with documented custom MLX extension; examine ownership/aliasing and synchronization. If external Metal arena required, validate interop or mark unsupported. Do not claim successful paging from a contiguous gather.
- Freeze ADRs: core/backend separation, C ABI, model/state types, memory policy and test harness. Establish CMake/CI on macOS ARM64 and Linux ARM64 (native runner preferred; emulation not performance evidence).

**Exit:** reproducible C++ GPU smoke test, source/SDK lockfile, baseline CSV/JSON, capability matrix, documented direct-paging feasibility/risk. No performance claim yet.

### M1 — Single-request native inference

- Resolve the native recipe from an unchanged snapshot. Verify the locked files and chat template. Expose both prompt and token-ID input through the C++ CLI.
- Implement native affine 4-bit weight loading and quantized GEMM/matvec; BF16/FP16 KV, greedy then CPU reference sampling, EOS/stop, streaming CLI.
- Implement contiguous KV cache with bounded growth, avoid per-layer host sync, measure loading and evaluation peak. Add layer-level logits golden tests.
- Validate cursor, append range, KV dtype and candidate shapes before cache publication. Rejected steps preserve both live roots and the cursor.
- Preserve M1.08 GPU attribution. M1.09 qualifies Qwen2.5-1.5B-Instruct with FP16 KV. M1.10 must resolve the real Qwen3-4B BF16 greedy divergence and pass a separate text, token-ID and capacity gate.

**Exit** requires per-model greedy IDs, rendered text and layer tolerances against pinned MLX-LM, bounded load and KV growth, a Python-free installed command and explicit errors on unsupported inputs. Record latency, footprint and any miss against the 90% matched prefill and decode targets for M5.

### M2 — Lightweight engine core (weeks 5–6)

- Implement request slots/generation IDs, bounded ingress/completion/output, cancellation, deadlines, move-only leases and deterministic event loop.
- Implement backend registry/capability descriptors, static registration, C++ adapter and initial versioned C ABI; CPU reference tiny decoder and mock cost/event backend.
- Add logical allocation/reservation transaction, memory budget governor, model load budget and memory pressure policy. Keep dense physical state separate; no prefix-sharing false claims.
- Build same core on Linux ARM64 without MLX/Metal/Python. Unit/property tests and sanitizers for CPU/mock.
- M2.06 routes the installed prompt and token-ID paths through the engine. Compare both models with their M1 results, including terminal events, cancellation and budget rejection.

**Exit:** cancel/drain without use-after-free; 100k randomized mock lifecycle events with zero invariant failures; rejection under oversubscription; no unbounded growth in bounded queues; all required conformance tests pass. CPU reference is correctness-oriented, not a fast production CPU backend.

### M3 — Dynamic batching, chunked prefill and local serving

- Implement unified token progress and deterministic scheduling. Separate compatible decode/prefill groups unless true mixed execution supported.
- Implement dense compatible batching, variable lengths/masks, chunk candidates 128/256/512/1024, prefix placeholders and queue fairness/aging.
- Benchmark batch 1/2/4/8, varying contexts and prompt bursts. Calibrate cost model and choose prefill quota/ITL budget. Measure padding waste and copies.
- Deliver a bounded local streaming adapter and operational metrics for `serve-stable`. Replay below capacity, at the target offered rate, and through a burst/recovery profile. Compare supported same-Mac workloads with pinned vLLM Metal.

**Exit:** batched/chunked outputs match individual/full prefill; no starvation under controlled workload; measurable decode tail-latency improvement with chunking under mixed arrivals versus whole-prefill baseline (target >=20% P95 ITL reduction, if workload supports it); no >5% batch-1 regression from M1 after controlling conditions. If dense batching increases memory/time, restrict admitted shape groups rather than hiding fallback.

### M4 — Physical paged KV and radix prefix reuse

- Implement physical pages/slot mapping through validated MLX extension or native Metal arena. Paged decode uses direct page-table addressing, no full-context KV gather; maintain dense reference path.
- Implement compressed page-aligned radix trie, namespace isolation, immutable published pages, reference counting, leaf eviction, exact-hit logits replay, private partial tails and generation-safe handles.
- Validate non-contiguous pages, chunk masks, GQA, long context, forked prefixes, cancellation, failure and page recycling. Profile page-write/gather traffic and allocator behavior.
- Benchmark page size and split-KV thresholds. Tune prefix-aware scheduling with aging. Add optional dense snapshot prefix reuse only if safe and budgeted.
- Profile the M0 route B bridge at full model depth and compare synchronization, traffic and end-to-end decode against dense. Evaluate vLLM Metal's native primitive design if the bridge dominates the critical path. Keep unsafe or unproven paths unsupported. [vLLM Metal kernels](https://github.com/vllm-project/vllm-metal/blob/main/vllm_metal/metal/README.md)

**Feature exit:** all cache tests pass; trace confirms direct physical paged decode with no O(context) reconstruction; cached vs uncached output parity; unique pages for shared prefixes match formula (plus measured metadata); warm shared-prefix TTFT at least 30% lower than cold path on a declared >=75%-reusable long-prompt fixture (proposed target); paged decode >=90% dense baseline batch-1 on nominated context sizes or keep feature experimental. If interop fails, ship dense-only with an explicit capability flag and document the blocker; do not label it PagedAttention.

### M5 — Execution/runtime optimization

- Reuse persistent request/batch buffers. Minimize CPU-side allocations and full-logits reads. Introduce device sampler if supported.
- Overlap scheduling with backend work under one-in-flight or bounded two-plan model; preserve dependency, cancellation and memory semantics. Compare actual CPU/GPU timeline with serial path.
- Profile quantized matvec vs GEMM, SDPA vs paged attention, shape specialization, graph compilation/cache and M5 GPU neural accelerator selection. Only develop custom fused RoPE/page-write or GEMM when evidence identifies bottleneck.
- Optional 8-bit/4-bit KV compression experiment: explicit layout/capability, numerical evaluation, scale overhead and speed benefit. Do not silently change cache precision.

**Exit:** target ≥1.00× matched MLX-LM batch-1 decode. Score the ≥1.15× shared-prefix goodput target on the explicitly matched paged workload. Record comparable concurrent results for dense serving and the same-host vLLM Metal comparison. Every stable profile must independently meet its absolute operating and footprint limits. Accept optimizations with repeatable benefit and preserved correctness.

### M6 — Optional backend SDK and speculation

- Exercise typed descriptors through an independent dynamic/static example and graph-only adapter. Freeze public backend ABI v1 after a real second backend exercises the contract with production-shaped work. Keep the M2 embedding API on its own release path.
- CPU backend tiny-model parity and optionally NEON quantized kernel prototype. Vendor NPU graph-only example uses fixed prefill/decode profiles with opaque state; no true NPU performance claims until real hardware.
- Optional n-gram greedy speculation, transactional tentative state and verify/rollback. Exact stochastic spec sampling is a separate gate; default off. Tune based on acceptance and queue pressure.

**Exit:** separate backend builds without source changes to scheduler/state policy; all mandatory ABI conformance cases pass; unknown version and unsupported feature reject cleanly. Speculation ships only if parity and measured gain on target workload; otherwise disabled. Real second-vendor NPU is follow-on milestone M8 when SDK/hardware exists.

### M7 — Release qualification by profile

- Run the locked benchmark matrix, absolute latency/capacity/footprint gates and 24-hour target soak. Measure repeated unload/reload and supervised recovery on the installed package.
- Validate process footprint, no growing unreleased live objects, graceful pressure, zero crashes or corruption in soak. Separate allocator cache retained bytes from leaks. Verify shutdown, reload and plugin lifecycle.
- Deliver installable native library/CLI, support matrix, reproducible configs, performance report, notices and operator docs. Include the daemon for serving profiles and the external SDK only when its own gate passes.
- M7.01 freezes a qualification row for each model. M7.05 repeats the CLI tests offline after relocation with only the installed resources and read-only snapshots.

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

Keep M0 locks for relative regression. Freeze separate user-facing latency, attainment, rejection, recovery and footprint limits by hardware/model tier before tuning. Include arrival-rate sweeps, cold startup, ready/idle/peak and post-unload footprint, and installed package bytes without weights. The baseline target for M1 is ≥90% of MLX-LM prefill and decode separately. Scheduler and metadata CPU cost target remains <10% of the iteration critical path on the nominated profile. Report the ledger's hard cap and measured OS footprint independently. [Benchmark protocol](../../adr/0006-benchmark.md)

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

## 7. Next engineering checkpoint

Develop the M1.09 resolver and tokenizer alongside M2.03–05. Reproduce the Qwen3 BF16 divergence early. M1.10 reuses the verified M1.09 text adapter and qualifies the Qwen3 recipe independently. M2.06 joins these results to the engine. [Native CLI decision](../../adr/0007-native-qwen-text.md)

Reference source links: [MLX C++ build](https://ml-explore.github.io/mlx/build/html/install.html), [MLX-LM](https://github.com/ml-explore/mlx-lm), [MLX-LM releases](https://github.com/ml-explore/mlx-lm/releases), [MLX memory header](https://github.com/ml-explore/mlx/blob/main/mlx/memory.h), [MLX custom extensions](https://ml-explore.github.io/mlx/build/html/dev/extensions.html), [Apple M5 neural accelerators](https://machinelearning.apple.com/research/exploring-llms-mlx-m5), [vLLM V1](https://docs.vllm.ai/en/stable/usage/v1_guide/), [SGLang paper](https://arxiv.org/abs/2312.07104). See detailed architecture for contracts and source anchors.


## 8. Detailed implementation plan index

| Document | Work packages | Main output |
|---|---:|---|
| [Execution guide](../../implementation/high-level/00-execution-guide.md) | Shared | Evidence schema, test conventions, definition of done, benchmark contract |
| [M0](../../implementation/detailed/M0-feasibility.md) | 6 | API spikes, dependency lock, golden and baseline, paging decision |
| [M1](../../implementation/detailed/M1-native-inference.md) | 10 | Dense KV, GPU trace, Qwen2.5 text and native Qwen3-4B generation |
| [M2](../../implementation/detailed/M2-engine-memory.md) | 6 | Request lifecycle, typed ABI, memory, installed engine CLI and embedding |
| [M3](../../implementation/detailed/M3-scheduler-batching.md) | 6 | Token scheduler, dense batching, chunking and cost calibration |
| [M4](../../implementation/detailed/M4-paged-radix.md) | 6 | Page leases, radix trie, direct Metal paging and feature gate |
| [M5](../../implementation/detailed/M5-performance-runtime.md) | 6 | Profiling, buffers, async overlap, sampling, kernels and qualification |
| [M6](../../implementation/detailed/M6-backend-sdk.md) | 5 | ABI freeze, external plugin, graph-only example, conformance, optional speculation |
| [M7](../../implementation/detailed/M7-release-qualification.md) | 6 | Release matrix, regression, soak, benchmark, packaging and decision |

Each work package defines targets, dependencies, and evidence. M1.08 records completed GPU attribution evidence. Only permitted comparative target misses can receive a documented release exception. Required absolute and safety gates hold the selected profile until they pass.
