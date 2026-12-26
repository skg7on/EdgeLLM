# EdgeLLM Runtime — Core architecture concept

**Architecture concept | Updated 2026-12-06**

## 1. Mission and design boundary

Build an ARM64-first, memory-budgeted C++20 autoregressive text inference runtime, with independently developed scheduling, request state, prefix indexing, memory ownership and accelerator integration. Start on Apple M5/M5 Pro GPU with MLX C++, using MLX-LM as a compatibility oracle and benchmark. Subsequently integrate Linux ARM64 + vendor-specific NPUs without changing scheduler semantics. This is a new inference runtime, not a new tensor algebra library: reuse vendor primitives and optimized kernels when available.

The first product is an embedded dense engine for local text generation with Qwen2.5-1.5B-Instruct. Qwen3-4B follows the same CLI contract with independent BF16 qualification. [ADR 0007](../../adr/0007-native-qwen-text.md) defines checkpoint discovery and native text processing. Local serving adds compatible batching, chunked prefill and a bounded streaming adapter. Paged serving adds direct physical KV and isolated exact prefix reuse. The target matrix covers one device and one loaded model, 4-bit affine weights, qualified FP16/BF16 KV, 1–8 sessions and 2K–16K contexts. Publish only measured supported combinations. [Production profiles](02-detailed-architecture.md#148-product-profiles-and-operating-envelope)

Apple M5 GPU neural accelerators (matrix hardware exposed via Metal 4) are distinct from the standalone Apple Neural Engine (ANE). MLX targets the GPU/CPU here; ANE support is out of scope [R1–R3]. MLX-LM is primarily Python model/runtime code; model definitions must be ported to C++ or converted offline, not simply linked as a C++ library [R4].

## 2. Architecture at a glance

```mermaid
flowchart TB
    APP[Embedded C++ API / CLI / optional HTTP SSE]
    R[Request Runtime: sessions, streaming, cancellation]
    S[Token Scheduler: time + token + memory budget]
    C[State Manager: radix prefix index, logical pages, leases]
    P[Execution Planner: batch IR, shape buckets, model plan]
    B[Backend Registry and capability negotiation]
    APP --> R --> S --> P --> B
    S <--> C
    C <--> B
    B --> MLX[MLX backend: C++ arrays, fast ops, Metal extensions]
    B --> CPU[ARM CPU reference backend]
    B --> NPU[Vendor NPU plugin: compiled graph / native ops]
    MLX --> M5[Apple M5 GPU / unified memory]
    CPU --> ARM[ARM64 NEON / optional SVE2]
    NPU --> HW[NPU + SRAM / DDR / DMA]
    T[Telemetry + budget governor + trace recorder] --- S
    T --- C
    T --- B
```

| Plane | Owns | Does not own |
|---|---|---|
| Request/control | lifecycle, fairness, deadlines, cancellation | device arrays, kernels |
| State | logical pages, prefix identity, leases and eviction | physical layout or device pointers |
| Planning | immutable execution batch and model semantics | vendor graph handles |
| Backend/data | physical allocation, compiled plans, kernels, events | admission policy or client state |

The backend is responsible for physical storage. A logical page is not evidence of physical paged attention. A backend may support dense state only, paged physical storage, or opaque vendor state. Capability negotiation selects a correct execution mode before admitting requests.

## 3. Combine the strengths of vLLM and SGLang

| Reference mechanism | EdgeLLM decision | Priority |
|---|---|---|
| vLLM unified token scheduler [R5] | one progress-based scheduler; separate compatible execution groups when required | P0 |
| vLLM PagedAttention [R6] | logical page table plus actual paged kernel only on capable backends | P0 logical / P1 physical |
| SGLang RadixAttention [R7] | page-aligned compressed radix trie, exact token matching and reuse | P1 |
| vLLM async scheduling | one owner thread; immutable plan; bounded completion queue | P1 |
| MLX-LM quantized model and cache [R4] | native affine 4-bit weight path, compare identical converted weights | P0 |
| SGLang cache-aware admission | saved-prefill-cost scoring with aging and quota | P1 |
| Graph replay/compilation | backend-specific shape buckets; MLX compile is not CUDA Graph | P2 |
| Speculative decoding | opt-in exact verification with transactional cache state | P2 |
| HiCache, offload | unified-memory aware; host/SSD offload only if measurable benefit | P3 |
| TP/EP/P-D disaggregation | no dependency or implementation until proven necessary | deferred |

## 4. Design rules for ARM and restricted memory

- Single scheduler owner and one device submission owner (may initially be the same thread). Do not copy vLLM's process-per-role architecture. Tokenization and network I/O use bounded workers.
- No Python interpreter, GC, global tensor framework API, heavyweight actor framework, or RPC in the runtime core. C++20 RAII, spans, variants, move-only leases, stop tokens and bounded queues. Coroutines only at asynchronous I/O and completion boundaries; avoid per-token/per-op coroutine allocation.
- Unified memory is one physical resource: do not count CPU RAM and GPU VRAM as independent pools on Apple. Track allocator reservations, active allocations, scratch, OS headroom and pressure without double-counting [R2,R8].
- Never silently fall back from a fused quantized device operation to full-model dequantization, or from full attention to sliding window. Reject unsupported features or select an explicit tested alternative.
- Keep the portable model representation small: embedding, linear (including quantized), normalization, RoPE, attention, gated activation, residual, logits. Backends may fuse entire layers or compile a full decode graph.
- Prefer correctness and bounded memory over speculative scheduling speed. Every in-flight command retains its state leases until actual completion.
- Keep only the most important evidence in the repository: under `artifacts/Mx/Mx.yy/` retain `gate.json`, `gate-inputs.json`, `README.md` and structured result summaries (digests, measurements, trace data). Raw logs, verbose traces, inventories and environment dumps are pruned once summarized; record the raw snapshot commit and reproduction commands so pruned files remain retrievable from git history.

## 5. First backend plan

1. Use native MLX C++ model forward implementations, MLX-LM checkpoint formats, native quantized matmul, fast normalization/RoPE/SDPA. Start with a contiguous per-session cache and a single sequence.
2. Introduce compatible dense batching, chunked prefill and memory-aware admission. Measure copies, padding and graph materialization overhead.
3. Prototype a custom MLX/Metal paged attention + page-write extension. Avoid rebuilding contiguous KV from the full context on each decode iteration. If MLX functional array semantics prevent stable in-place pool mutation, prove an alias-safe custom primitive or keep a backend-owned native Metal arena with explicit synchronization. Do not rely on undocumented MLX internals without pinning and tests.
4. Enable radix prefix sharing on physical pages when the kernel path passes correctness and performance gates. Retain a dense fallback that only advertises capabilities it actually supports.
5. Profile M5 native neural-accelerator paths before custom GEMM development. Use Metal 4 specialization only where supported and beneficial. [R1,R3,R9]

## 6. Definition of success

- Correct tokens/logits compared with MLX-LM on pinned model artifacts and sampling configuration; verified cache equivalence, cancellation and memory bounds.
- No runtime Python or dependence on MLX in the portable core. Build the core + CPU reference on Linux ARM64.
- On M5, initial single-request prefill and decode throughput >= 90% of matched MLX-LM baseline; final target >= 100% for batch 1 with improvements on shared-prefix or concurrent workloads (proposed gates).
- On each supported device tier, measure installed size, startup, ready and peak footprint, and reclaim after unload. Qualify absolute TTFT and ITL at a declared offered load for serving and compare matched workloads against vLLM Metal on the same hardware. [Benchmark protocol](../../adr/0006-benchmark.md) · [vLLM Metal architecture](https://github.com/vllm-project/vllm-metal#architecture)
- True physical paging with no O(context) KV gathering in decode, or explicit dense-only capability; no unmeasured claim of paging speedup.
- Mock or CPU backend validates portable interfaces; a real second vendor backend is required before claiming NPU portability in production.

## 7. Source references

- [R1] Apple, [Exploring LLMs with MLX and the Neural Accelerators in the M5 GPU](https://machinelearning.apple.com/research/exploring-llms-mlx-m5).
- [R2] MLX, [Documentation and unified memory model](https://ml-explore.github.io/mlx/build/html/index.html).
- [R3] MLX, [C++ build and install](https://ml-explore.github.io/mlx/build/html/install.html).
- [R4] [MLX-LM repository](https://github.com/ml-explore/mlx-lm), [generation](https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/generate.py), [cache](https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/models/cache.py).
- [R5] vLLM, [V1 architecture](https://docs.vllm.ai/en/stable/design/arch_overview/), [V1 guide](https://docs.vllm.ai/en/stable/usage/v1_guide/).
- [R6] Kwon et al., [Efficient Memory Management for Large Language Model Serving with PagedAttention](https://arxiv.org/abs/2309.06180).
- [R7] Zheng et al., [SGLang: Efficient Execution of Structured Language Model Programs](https://arxiv.org/abs/2312.07104).
- [R8] MLX, [memory API header](https://github.com/ml-explore/mlx/blob/main/mlx/memory.h).
- [R9] MLX, [custom extensions](https://ml-explore.github.io/mlx/build/html/dev/extensions.html), [Metal attention dispatch](https://github.com/ml-explore/mlx/blob/main/mlx/backend/metal/scaled_dot_product_attention.cpp).

See the detailed architecture and implementation roadmap for contracts and test gates. URLs are upstream references, not version locks; pin exact commits during milestone M0.


The [detailed architecture](02-detailed-architecture.md) defines the ownership and product contracts. The [implementation plans](../../implementation/detailed/README.md) specify evidence required for each candidate.
