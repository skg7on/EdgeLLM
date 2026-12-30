# EdgeLLM Runtime — Detailed software architecture specification

**RFC 0.3 | 2026-12-06 | Proposed design**

Section 14 governs ownership, execution, and release contracts. Section 15 maps requirements to the [M0–M7 plans](../../implementation/detailed/README.md). Revision 0.3 adds production profiles, strengthens the commit boundary, and defines serving, capacity, and qualification requirements.

## 1. Requirements and architectural constraints

| ID | Requirement | Verification |
|---|---|---|
| FR-01 | Load one local dense decoder-only model from an approved HF/MLX checkpoint | Golden manifest and weight validation |
| FR-02 | Stream tokens, cancel, enforce limits, serve multiple independent requests | API and stress tests |
| FR-03 | Unified token progress, chunked prefill, continuous batching | Deterministic simulator and real backend tests |
| FR-04 | Bounded memory; no unsafe page reuse; exact prefix reuse when paging/snapshot capability is enabled | Property tests, peak memory traces |
| FR-05 | Built-in registry with native MLX and independent CPU/mock implementations. External plugin SDK gated separately | Native ARM64 build, built-in conformance, optional plugin conformance |
| FR-06 | Native 4-bit affine weights, FP16/BF16 activation and KV where supported | MLX-LM parity tests |
| FR-07 | Generate text offline from a pinned Qwen snapshot using the installed C++ CLI | Per-model prompt, token, UTF-8 and relocation checks |
| NFR-01 | C++20, no Python/GC or MLX headers in portable core | Dependency and build checks |
| NFR-02 | Bounded queues, configurable cache and workspace budget, graceful memory pressure | Fault injection and pressure tests |
| NFR-03 | Same-model MLX-LM performance parity and profile-specific latency, capacity and footprint limits | Frozen benchmarks and release budgets on each supported device tier |
| NFR-04 | No silent precision/context/semantic changes | Capability validation and error tests |
| NFR-05 | Deterministic scheduler replay, per-request observability | Trace replay and regression tests |

The initial scope is text generation on one device with one resident model. Exercise 1–8 active sequences and 2K–16K contexts where capacity permits. The first required model is the pinned Qwen2.5-1.5B-Instruct recipe. Qwen3-4B follows under the same command with separate BF16 qualification. Add larger models or other families with their own checkpoint, tokenizer, template, parity, and capacity evidence. Unsupported model, attention, precision, and tokenizer combinations fail closed. Training, distributed inference, multimodal input, and standalone ANE support are outside the first product scope.

## 2. Package architecture and dependency rules

```text
edgellm/
  CMakeLists.txt                 # C++20; feature gates; target-scoped flags
  cmake/                         # ARM64/macOS/Linux toolchain, dependency locks
  include/edgellm/
    engine.hpp                   # public embedding interface
    types.hpp                    # status, IDs, request options, events
    backend/abi.h                # C ABI, opaque handles, descriptors
    backend/cpp_adapter.hpp      # ergonomic C++ RAII wrapper
  src/
    runtime/                     # engine loop, request slots, queue, event reactor
    scheduler/                   # admission, time model, fairness, batching
    state/                       # page pool, radix trie, leases, budget governor
    model/                       # model spec, model registry, graph recipe
    weights/                     # checkpoint manifest, validation, format metadata
    tokenizer/                   # tokenizer adapter, streaming detokenization
    execution/                   # BatchIR, planner, capability selection
    sampling/                    # reference sampler, logits policy
    telemetry/                   # counters, trace and replay
  backends/
    cpu_ref/                     # tiny correctness backend; optional NEON
    mock/                        # deterministic costs/events/memory, fault injection
    mlx/                         # only target that links MLX; Apple-only
      model/                     # native Qwen/Llama forward lowering
      runtime/                   # device, stream, allocator, completion adapter
      cache/                     # dense and experimental paged state
      kernels/                   # custom MLX/Metal code, gated by capabilities
    vendor_template/             # SDK integration guide and plugin example
  apps/{cli,server}/
  tools/{convert,bench,trace_replay}/
  tests/{unit,property,conformance,golden,integration,perf}/
  docs/{adr,design}/
```

Dependencies flow apps -> engine -> scheduler/state/planner -> backend ABI. The model schema is shared data; hardware headers stay in backend targets. CMake options: EDGELLM_MLX, EDGELLM_CPU_REF, EDGELLM_SERVER, EDGELLM_TESTS, EDGELLM_DYNAMIC_PLUGINS. Recommended small third-party dependencies: JSON parser (e.g. nlohmann/json), a verified tokenizer implementation or SentencePiece for supported formats, optional lightweight HTTP library. Do not claim SentencePiece supports all HF BPE/tokenizer.json semantics. Use an offline Python conversion/parity harness only in tools; runtime remains C++.

## 3. Public API and execution ownership

```cpp
// Conceptual C++20 interface; project-defined Result<T>, not std::expected (C++23).
using RequestId = uint64_t;
using TokenId = int32_t;
struct RequestSpec {
    std::vector<TokenId> prompt;
    uint32_t max_new_tokens;
    SamplingOptions sampling;
    uint64_t isolation_domain;
    std::chrono::steady_clock::time_point deadline;
};
struct TokenEvent { RequestId id; TokenId token; uint32_t position; };
class Engine {
public:
    Result<RequestHandle> submit(RequestSpec request);
    Result<Event> poll(RequestHandle&, std::chrono::milliseconds timeout);
    void cancel(RequestId) noexcept;
    Result<void> shutdown(std::chrono::milliseconds timeout);
};
```

RequestHandle owns client lifetime, not GPU buffers. Session ID can be reused across turns for affinity, but cache lookup is by verified token history and execution identity; arbitrary session strings never authorize state sharing. Limit prompt bytes, token count, generated length, outstanding requests, queued bytes and output buffer. API threads push bounded commands; backpressure returns explicit resource-exhausted or cancels slow readers by policy. Never block the device scheduler on HTTP/SSE clients.

### 3.1 Threads and modern C++ patterns

- Single mutable scheduler owner (std::jthread, stop_token). It owns request slots, radix index, logical pages, counters and policy state. No global lock over inference execution.
- Device submission owner is initially scheduler thread or one dedicated worker if profiling demonstrates benefit; it owns MLX streams and backend context. Backend completion is delivered through a bounded SPSC queue or explicit poll. No assumption that MLX supports arbitrary concurrent stream operations.
- Small bounded tokenizer/HTTP pool, sized by workload and CPU budget. No thread per sequence. macOS QoS hints rather than assumed CPU affinity; Linux can optionally use affinity and NUMA.
- C++20 RAII for allocation/event handles; std::span for non-owning views (only while backing memory is leased); std::variant for closed internal messages; concepts for statically validated backend adapters; pmr pools for transient metadata. Use move-only ownership for reservations/leases. No coroutine per token/operator; await I/O or device completion using explicit promise allocation strategy.
- Prefer simple mutex+condition variable queues until contention measurement supports lock-free SPSC; do not invent an MPMC algorithm. Never spin on idle device.

### 3.2 Request state machine

```mermaid
stateDiagram-v2
    [*] --> Queued
    Queued --> Runnable: admitted / prefix matched
    Runnable --> InFlight: plan reserved + submitted
    InFlight --> Runnable: completion committed
    InFlight --> Draining: cancel / timeout
    Draining --> Cancelled: completion / safe reclaim
    Runnable --> Preempted: pressure / no in-flight lease
    Preempted --> Queued: replay retained history
    InFlight --> Finished: EOS / length / stop
    Queued --> Cancelled
    Runnable --> Cancelled
    InFlight --> Failed: device error / safe teardown
    Finished --> [*]
    Cancelled --> [*]
    Failed --> [*]
```

Every RequestSlot has (slot index, generation), immutable input history, generated tokens, committed KV token count, pending token IDs, cache leases, sampling RNG state, deadline, priority, cancellation flag and last completion epoch. Prefill samples the first output from the final prompt token's logits; that sampled token is emitted but its KV is not yet computed. Next decode consumes it. Keep sampled/output cursor and committed cache cursor distinct. EOS must not trigger a further unnecessary step. Requests with empty prompt require explicit model BOS policy or rejection.

## 4. Token scheduling subsystem

Define C_i = committed KV tokens; U_i = known input/history tokens that should be processed; demand = U_i - C_i. For ordinary decode U_i includes the latest sampled token. New prompt work, recomputation and verification share the token progress abstraction [R1]. Each batch is constrained by:

- sum of scheduled query tokens <= token budget;
- active requests <= configured cap;
- all reserved pages + in-flight pages + scratch <= admissible capacity;
- predicted iteration time <= target ITL budget when possible;
- supported mode, shape, attention state layout and model identity.

The first iteration of the scheduler uses deterministic decode-first + age-based prefill admission. Select a compatible group; do not claim mixed ragged prefill/decode if the backend only supports distinct modes. An urgent long-prefill request accumulates service credit, and a periodic prefill quota avoids starvation. If one request exceeds the entire budget, fail admission or clamp chunk length explicitly.

```text
on_iteration(now):
  drain_completion_queue(); commit or abort completed transactions
  drain_bounded_ingress(); expire cancelled/deadline requests
  refresh_memory_pressure_and_backend_costs()
  protect existing decode work with bounded decode reservation
  choose compatible runnable set; rank by age, priority, prefix saved cost
  for each eligible request:
    n = min(demand, chunk_limit, remaining_tokens)
    while n > 0 and predicted_time_or_memory_exceeds_budget: reduce n
    if n > 0: reserve logical+physical state and scratch transactionally
  if no work: sleep until event; return
  lower immutable batch descriptor; submit and retain leases
  if submit fails: rollback reservations; transition affected requests
```

Cost model (measured per backend, bucketed by mode/shape/precision): T_hat = dispatch + GEMM(shape) + attention(q_len, context) + cache writes + sampling + synchronization; account for measured overlap, not double count. Calibrate tables from microbenchmarks and use EWMA for recent deviations. For mixed batches use batch-level cost rather than summing unrelated single-request costs. With a large prefill chunk and decode latency conflict, choose smaller chunk or separate group. Initial chunk candidates 128/256/512/1024, device-specific tuning required. Cache-aware score is a bounded saved-prefill estimate plus age/priority, minus memory and deadline-risk penalties. No cache locality may override tenant isolation or starvation limits.

Async roadmap: initially at most one in-flight batch. Then prepare next plan while current executes, but do not submit a request's dependent token until available or use a backend-supported device-side dependency token. Pre-reserve all pages and scratch for overlap; stale request generation IDs reject old completions. Avoid duplicating buffers under pressure.

## 5. State manager: paged KV, radix reuse and hybrid readiness

### 5.1 Logical and physical separation

```cpp
struct PageId { uint32_t index; uint32_t generation; };
struct SequenceState {
    std::vector<PageId> logical_pages;
    uint32_t committed_tokens;
    uint32_t reserved_tokens;
};
struct PageMeta {
    uint32_t refs;          // active sequences + prefix index ownership
    uint32_t inflight;      // device command leases
    uint16_t valid_tokens;
    PageState state;        // free, reserved, committed, retiring
    uint64_t last_use_tick;
};
```

Fixed-size page span P = 16 or 32 initially (benchmark 8/16/32/64). A logical page covers all relevant layer state for P tokens; backend maps it to layer-local physical pages. GPU layout is backend-defined; an initial Metal layout candidate is K/V [layer][physical_page][kv_head][token_in_page][head_dim] with aligned strides, or layer-separated buffers; choose coalescing/quantization layout by profiling. Metadata should use compact uint32 physical indices and reusable flat buffers. Backend can provide opaque dense per-session state where true paging is unavailable.

Allocation invariants: no page is writable by multiple sequences; publish only fully computed immutable pages; a partial tail is private (copy-on-write if shared by explicit snapshot); reserve before submit; increment in-flight leases before exposing descriptors; reclaim only refs == 0 AND inflight == 0 after actual fence. Completion advances committed cursor atomically in owner thread; failure aborts unpublished state and invalidates affected cache ranges. Generation prevents ABA use-after-free. Device fatal errors invalidate all affected physical state and recreate backend context or fail engine, never pretend success.

### 5.2 Prefix cache

Use a compressed radix trie whose edges contain exact token sequences, aligned to page boundaries, and whose terminal data references immutable full logical pages. Lookup returns longest valid prefix, page handles, reused token count, and a lease. Split nodes on page boundary for divergent requests. The key namespace contains model revision/weight hash, model architecture, tokenizer/chat-template version, RoPE/position/mask semantics, KV precision/format, backend layout version and isolation domain. Compare tokens exactly; hash accelerates lookup, never serves as sole proof. Do not reuse KV across different model configurations or tenants without explicitly authorized domain.

Exact prompt hit has a subtlety: KV alone does not generally contain next-token logits. Unless separately storing validated logits, match at most floor((prompt_length-1)/P)*P processed tokens in the page-aligned trie; replay the final prompt token and any remaining partial-page range, while retaining prior immutable pages. Never append duplicate KV at an already committed position. Prefix publishing and lookup use committed state only; do not cache unverified speculative tokens.

Eviction: drop unpinned cold leaves first (leaf LRU or size/cost-aware); release trie references, remove dead ancestors, then free physical pages only when in-flight references end. The total memory cost is unique physical pages, not sum of reference counts. Use a bounded metadata pool and maximum radix nodes. No page-level sharing for dense fallback unless backend implements exact immutable snapshot semantics and accounting. Dense prefix cache may save compute but duplicate bytes; report separately.

### 5.3 Budget governor

For conventional GQA with uniform layers, bytes/token = 2 * L * Hkv * D * bytes_element. For P tokens, raw page bytes = P * bytes/token. The physical arena is charged once; logical occupancy and reference counts are tracked independently (see §14.3). Actual budget includes alignment, scales/zeros, padding, page table and backend allocator overhead. Query real backend size rather than assuming theoretical weight size.

Illustration: 32 layers, 8 KV heads, head dim 128, FP16 -> 128 KiB/token -> 1 GiB/8192 tokens -> 2 MiB/16-token logical page. An 8B 4-bit model has nominal 4 GB weights before scales, unquantized tensors and alignment. Suppose measured resident weights = 5 GiB, runtime/scratch = 2 GiB, other overhead = 1 GiB and application limit = 12 GiB: at most 4 GiB for KV, equivalent to 32768 raw tokens or four 8K contexts before fragmentation and safety margin. This is a hypothetical capacity calculation, not an M5 benchmark. Actual checkpoint determines shape.

| Budget term | Meaning |
|---|---|
| W | unique resident model weights |
| K | actual resident KV arena including inactive cached pages |
| X | peak execution workspaces, activations, graph buffers |
| H | host metadata, queues, tokenizer, non-MLX allocations |
| A | allocator retained unused buffers and transient load peak not already counted |
| R | safety reserve for estimates and runtime fluctuation |

Require W + K + X + H + A + R <= application limit. The configured limit is selected below physical RAM after OS and concurrent-app headroom; no double counting mapped/shared pages. MLX active/cache/peak counters are not total process footprint; use macOS footprint/pressure/swap observations alongside backend counters, not their naive sum. When direct Metal allocations are separate from MLX counters, track them explicitly. On Apple unified memory, host offload into same DRAM is not a new memory tier; it may reduce device allocator constraints but does not inherently increase physical capacity. Pressure policy: stop new admission -> shrink speculative/overlap buffers -> evict inactive prefix -> preempt non-in-flight low-priority request and replay -> reject if insufficient. No implicit OS swap strategy; never silently truncate full-attention history. Optional sliding window only for models that specify it or explicit documented approximation. No unconditional wired memory.

## 6. Model and checkpoint representation

ModelSpec contains vocabulary, layers, hidden size, attention head count, KV heads, head dim, intermediate size, norm epsilon, RoPE base/scaling and positions, tie embeddings, special tokens, dtype, per-tensor quantization spec, architecture version and maximum context. Weight manifest contains tensor names, shapes, dtype, shard path/offset, format, scale/bias tensors, group size and expected checksums. Validate sizes with overflow-checked arithmetic before allocating. Reject unknown model type and unsupported quantization. Do not auto-transpose or repack entire weights without peak budget reservation. Load one shard at a time, measure actual allocations, and avoid redundant model copies. Mmap only if supported and safe; MLX may materialize arrays during evaluation, so zero-copy must be proven.

Model recipe is small and declarative, not ONNX/MLIR replacement. Portable operators: Embed, Linear, QuantLinear, RMSNorm, RoPE, Attention, GatedMLP, Add, Logits; backend can choose per-op lowering or fused/full-model graph. A recipe describes exact Qwen3 Q/K normalization, GQA mapping, mask, positional offsets and logits projection; compare layer boundaries against reference. Different architectures registered through factories. Backend owns actual arrays and plan. A vendor that supports only fixed shapes or opaque state can compile separate prefill/decode profiles and advertise limitations; no forcing arbitrary tensor ops into a fixed-graph SDK.

The [native Qwen contract](#148-product-profiles-and-operating-envelope) requires both token IDs and text for each qualified model. Other recipes may expose token IDs alone. Verify exact normalization, pretokenization, added tokens, BPE and template behavior. Test multilingual text, whitespace, BOS/EOS, UTF-8 boundaries and stop strings spanning tokens.

Use stable tie-breaking for greedy sampling and deterministic request-local randomness for temperature, top-k and top-p sampling. Compare processed distributions across libraries. Profile CPU sampling and avoid full vocabulary transfers when device sampling is available. Disclose any approximation.

## 7. Batch IR and execution planner

```cpp
struct BatchItem {
    RequestId id; uint32_t generation;
    uint32_t input_offset, q_len, prior_kv_len;
    uint32_t page_table_offset, page_count;
    uint32_t output_logits_offset;
    uint32_t position_offset;
    StepKind kind; // prefill, decode, verify
};
struct BatchIR {
    std::span<const BatchItem> items;
    std::span<const TokenId> packed_tokens;
    std::span<const uint32_t> positions, query_offsets, physical_page_ids;
    std::span<const uint32_t> write_slots;
    ModelHandle model;
    StateLayoutId layout;
};
```

BatchIR represents flattened query tokens and context metadata; no backend arrays in core. Query offsets delimit ragged queries. Write slots map tokens to reserved private storage. Backend uses device-side physical layout descriptors. Non-paged backend may instead bind per-sequence opaque state handles; the planner selects compatible groups. Persistent request slots separate stable state from temporary batch buffers. Backend can lower to padded dense masks, packed ragged kernels or fixed-shape compiled profiles. For chunked prefill, attention must see all prior KV and causal within chunk; positions reflect absolute history. Only last prompt token requires sampling logits; no intermediate logits readback unless required. Decode input token and sampling result flow through event; backend can keep next token device-resident if dependency and cancellation contracts allow.

## 8. Accelerator backend design and plugin ABI

### 8.1 Interfaces and negotiation

| Contract | Required capabilities |
|---|---|
| Registry / device | enumerate, probe, open, close, version and compatibility |
| Model | load validated manifest, return resident bytes, unload |
| State | allocate/free/cache layout, opaque sequence state or physical pages; optional copy/snapshot |
| Planner | compile/prepare compatible shapes; report workspace upper bound |
| Executor | submit immutable batch, poll/wait completion, cancel/drain if supported |
| Telemetry | active/reserved/peak bytes, pressure, timings, error reason |

Capability fields: supported model families, quant formats (bits/group/scale type), activation/KV dtype, max context and batch, alignment/page sizes, state modes (dense, paged, opaque), prefix sharing, ragged/mixed batch, snapshot/rollback, async submission/completion, graph shapes, device sampling and direct memory transfer. Use boolean/enum fields with versioned structures; report limits per model/plan. Required unsupported feature -> error; optional feature -> explicit alternative with telemetry. Negotiate before load and after model-specific shape planning. No backend-specific type in the portable public headers.

### 8.2 Self-registration and dynamic plugin boundary

Static built-in registration: explicit `register_mlx(Registry&)`, `register_cpu(Registry&)` invoked by generated built-in registrar. Avoid relying on linker retention or global static initialization ordering. External plugin exports a registration/query entrypoint; loader validates version, descriptor size, build compatibility, trusted path and unique backend ID; backend registers itself via the callback table. Static vendor SDKs can compile against the same header. Dynamic plugins are trusted native code, not a sandbox; load only configured paths and reject duplicate IDs. No unload while any device/model/buffer/event exists.

```c
/* Illustrative C-compatible ABI. All structures versioned; actual header in M0. */
typedef uint64_t ellm_handle;
typedef int32_t ellm_status;
typedef struct ellm_backend_v1 {
  uint32_t abi_version, struct_size;
  const char* backend_id;
  ellm_status (*probe)(const void* request, void* capabilities);
  ellm_status (*open)(const void* config, ellm_handle* device);
  ellm_status (*load_model)(ellm_handle device, const void* manifest,
                             ellm_handle* model);
  ellm_status (*reserve_state)(ellm_handle device, const void* spec,
                                 ellm_handle* state);
  ellm_status (*prepare)(ellm_handle model, const void* batch,
                           void* plan_info, ellm_handle* plan);
  ellm_status (*submit)(ellm_handle plan, const void* batch,
                          ellm_handle* event);
  ellm_status (*poll)(ellm_handle event, void* result);
  ellm_status (*release)(ellm_handle handle);
  ellm_status (*query_memory)(ellm_handle device, void* memory_info);
} ellm_backend_v1;
/* extern "C" in C++ */
ellm_status ellm_register_backend_v1(const void* host_api,
                                      const ellm_backend_v1** out);
```

The real ABI must replace illustrative void pointers with typed versioned POD descriptors, lengths, explicit endianness/enum values, stable error enums and handle kinds. Never cross ABI with C++ STL objects, exceptions, RTTI, `std::function`, or allocation ownership ambiguity. Caller-allocated output buffers or backend release function; backend copies immutable descriptors on submit or keeps them until event completion under lease. Event readiness is distinct from operation success. Document which calls are thread-safe; default single submission owner. Backend maps device errors to statuses; no exceptions cross C ABI. Define explicit shutdown/drain semantics and version negotiation (major mismatch reject, minor extension by struct_size). Validate function pointers and all descriptor dimensions. Avoid promising ABI stability until conformance passes.

Vendor checklist: implement capability probe; import supported weights or provide offline compiler; static shape profiles; explicit KV ownership and layout; queue event completion; memory estimation/telemetry; correct cancellation/drain; integration tests; benchmark against vendor SDK. For opaque graph-only devices, use bounded per-session states and no shared paging unless snapshot/share is proven. A mock backend verifies contract, not vendor production compatibility.

## 9. MLX backend on M5

MLX C++ API is available natively [R4,R5]. Link only in `backends/mlx`; inspect and pin source, deployment target, Xcode/Metal SDK and metallib distribution. MLX-LM is a Python reference [R6], not a native C++ LLM library. Use offline conversion + goldens. Native MLX supports optimized attention/quantized operations and custom Metal extensions [R7,R8].

### 9.1 Initial forward pass

```cpp
// Pseudocode: not a compiled MLX API listing; verify overloads at pinned commit.
Tensor forward(const Model& m, const BatchIR& b, CacheView kv) {
    auto x = embed(m.embedding, b.packed_tokens);
    for (auto& layer : m.layers) {
        auto h = rms_norm(x, layer.attn_norm);
        auto [q,k,v] = qkv_project(h, layer);  // quantized_matmul where applicable
        q = apply_model_q_norm(q, layer);
        k = apply_model_k_norm(k, layer);
        apply_rope(q,k,b.positions);
        auto next_kv = kv.append(layer.id,k,v,b.write_slots);
        auto attn = attention(q,next_kv,b,layer.mask);
        x = x + project(attn,layer.o);
        auto z = rms_norm(x,layer.ffn_norm);
        x = x + project(silu(project(z,layer.gate))*project(z,layer.up),layer.down);
    }
    return selected_logits(rms_norm(x,m.final_norm),m.lm_head,b);
}
```

Use MLX `fast::` RMSNorm/RoPE/SDPA and quantized matmul as supported by pinned headers; correct checkpoint affine group size and scale/bias semantics. Weight-only low-bit decode and prefill may dispatch different kernels. MLX lazy evaluation requires materializing state and logits with appropriate eval/async_eval boundaries; keep cache state roots reachable until completion. Avoid implicit `.item()`/host access in layer loop. One explicit evaluation/completion boundary per step where possible. Profile the exact C++ graph, not just Python timings. Async eval enqueues work; it is not a documented per-command fence guarantee by itself. The backend completion adapter may use a dedicated worker with synchronize until a reliable finer-grained event path is implemented. Drain before releasing state. No unsupported assumptions about MLX thread safety, in-place aliasing, buffer ownership or external Metal interoperability.

### 9.2 Dense baseline vs real paged attention

| Implementation | Purpose | Limitation |
|---|---|---|
| Dense per-sequence | Bring-up, correctness reference, low batch | Concatenation/padding/copy risk |
| Dense batched | Continuous batch when compatible, bounded masks | Variable length overhead, limited sharing |
| Paged direct Metal | Physical pages and gather-free decode | New kernel integration and correctness risk |
| Quantized paged KV | Reduced cache bandwidth/capacity | Scale metadata and numerical cost |

Custom paged extension must write new K/V by physical slot and attend to arbitrary page tables without materializing a contiguous history on each decode. Choose a fixed pool or budgeted slabs, per-layer K/V, page table as persistent device buffer, query length/head shape metadata. MLX arrays are generally lazy/functional; slice update may allocate/copy, so measure allocation and aliasing. Options: (A) documented MLX custom primitive with safe buffer semantics; (B) backend-owned Metal arena and custom attention with validated synchronization and interop; (C) retain dense backend until A/B works. Neither A nor B is assumed proven. Do not route through hidden host readbacks to connect MLX and Metal. MLX-LM upstream issue #1849 illustrates paged-attention integration work; it is not proof of a shipped general-purpose API [R9].

### 9.3 Paged attention algorithm

For each request/query/head, traverse logical page table; load K/V tiles from non-contiguous physical pages; apply GQA head mapping and correct causal mask. Accumulate FP32 online softmax (m, l, o): m'=max(m,max(scores)), l'=exp(m-m')*l + sum(exp(scores-m')), o'=exp(m-m')*o + sum(exp(scores-m')*v). Output o/l; handle empty/masked tiles without NaNs. Split context across threadgroups for small batch/long context; merge partial statistics with same formula. Benchmark split threshold, page size, threadgroup size, vector load alignment, register/shared memory, quantized KV unpacking. For prefill, use native dense SDPA initially where it is safe and bounded; commit K/V into pool with explicit copy accounted, or develop tiled paged prefill. Ensure no O(context) gather of old KV during decode (reading KV in attention is expected); verify via GPU trace and allocation counters. Test boundary pages, noncontiguous IDs, GQA, positions, mixed lengths, cancellation, page reuse, large logits, all-masked padding.

### 9.4 M5-specific optimization priority

1. Native quantized GEMM/matvec and fast attention (prefill vs decode profiles).
2. Chunked prefill + memory accounting; avoid unnecessary graph materialization.
3. Batched decode and device-side sampling where beneficial; CPU/GPU overlap without forced sync.
4. Direct paged attention, radix prefix reuse, metadata buffer reuse.
5. Evaluate `compile` / shape-bucket specialization and actual graph behavior; MLX compile does not imply CUDA Graph semantics. Cache compiled functions by model/layout/shape/precision; bounded LRU; verify compile warmup and memory.
6. M5 GPU Neural Accelerator path: confirm selected kernels through pinned MLX source and GPU profiling. Apple documents Metal 4 TensorOps/MPP use [R10]; do not assume every quantized kernel or custom kernel uses it. Metal custom fused RoPE/cache write, quantized matvec, or tiled prefill only after bottleneck evidence. Build feature gates for older GPUs/OS. No claim of ANE use.

## 10. Speculative and advanced execution

Start with n-gram proposals (no extra model residency) as experimental M6. Reserve tentative pages, verify a block with target, commit accepted prefix and corrected/bonus token as appropriate; rollback rejected suffix, RNG and cursor according to algorithm. Greedy verification first; exact stochastic acceptance/rejection must preserve target distribution with matching logits processors, tested separately. A sampled token is not committed KV until processed. Do not enable on opaque states lacking rollback. Enable only when batch/concurrency/context/acceptance metrics show benefit. Draft-model/EAGLE/MTP require extra model/state and are later optional plugins. Hybrid SWA/SSM requires state groups and prefix checkpoint semantics; defer until dense paging validated. Offload/SSD, distributed transfer, adapter/multimodal and model placement are non-goals until use case warrants cost.

## 11. Error handling, security and observability

All external files are untrusted: enforce tensor size and path bounds, reject symlinks escaping model root if policy requires, reject malformed JSON/weights, never execute checkpoint code, limit tokenizer inputs. Local server binds loopback by default; external access needs explicit auth/TLS via appropriate deployment, per-client quota and isolation. Trace records tokens only in opt-in debug mode; default anonymized request and prefix IDs. All resource errors typed: invalid model, unsupported feature, budget exceeded, cancelled, deadline, backend lost, internal invariant. Device timeout cannot guarantee preemption; keep leases and drain or destroy context safely. On shutdown stop admission, cancel queued work, drain in-flight work and release model before backend unload. Do not silently retry a partially streamed generation.

Metrics: TTFT, ITL (per token, P50/P95/P99), TPOT, prompt/output tok/s, SLO-goodput, queue delay, scheduler CPU time, submission overhead, backend execution/wait, cache hit tokens vs exact matched tokens, physical unique pages, fragmentation, evictions, recomputed tokens, peak allocator/footprint/swap, graph compile/fallback, sampling cost, cancellation latency, power/thermal data where supported. Emit versioned event trace with monotonic timestamp, batch ID, request generation, query/context lengths, precision, physical page counts, predicted and actual durations. Trace replay uses mock backend deterministic timings; later operator profiles can feed simulator. Never log secrets/prompts by default.

## 12. Testing and engineering gates

- Unit/property: page conservation, no double free, generation IDs, trie split/evict, tenant isolation, exact hit replay, budget arithmetic overflow, bounded queues, state machine, sampler distributions.
- Backend conformance: unsupported capabilities, invalid shapes, reserve/rollback, completion ordering, cancel while in-flight, stale handles, model unload, plugin ABI mismatch, device errors and memory telemetry.
- Numerical: export reference layer activations/logits via pinned MLX-LM, compare same weights/precision, masks, RoPE, GQA, cache states. Greedy token match on fixtures with stable top-1 margin; near-tie mismatches analyzed with numeric tolerances agreed per dtype. Compare 1-token and chunked vs whole prompt, cached vs uncached, contiguous vs paged, batched vs individual. Quantized KV separately assess accuracy on fixed corpus.
- Reliability: randomized arrivals/cancellations/long prompts, pressure, injected allocation errors, 24h soak on target; ASan/UBSan, TSan on CPU/mock, platform GPU validation. GPU sanitizer coverage is not assumed.
- Performance: matched MLX-LM same model revision, affine bits/group, dtype, prompt token IDs, output count, cache state, sampling and warmup; compare process cold load separately; no EOS bias (fixed token count test). For llama.cpp compare equivalent model quality and report different quant formats; not strict apples-to-apples. Record SKU, RAM, OS, SDK, commits, ambient/power state, thermal and repetitions. Report medians and tails, no fabricated speedup.

## 13. Source references and implementation anchors

[R1] [vLLM V1 unified scheduling](https://docs.vllm.ai/en/stable/usage/v1_guide/); [architecture](https://docs.vllm.ai/en/stable/design/arch_overview/).

[R2] [PagedAttention paper](https://arxiv.org/abs/2309.06180); [prefix cache identity](https://docs.vllm.ai/en/v0.15.1/design/prefix_caching/).

[R3] [SGLang / RadixAttention paper](https://arxiv.org/abs/2312.07104).

[R4] [MLX overview](https://ml-explore.github.io/mlx/build/html/index.html); [native C++ build](https://ml-explore.github.io/mlx/build/html/install.html).

[R5] [MLX memory header](https://github.com/ml-explore/mlx/blob/main/mlx/memory.h); [allocator implementation](https://github.com/ml-explore/mlx/blob/main/mlx/backend/metal/allocator.cpp).

[R6] [MLX-LM](https://github.com/ml-explore/mlx-lm); [Qwen3 implementation](https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/models/qwen3.py); [generation](https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/generate.py); [cache](https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/models/cache.py).

[R7] [MLX custom extensions](https://ml-explore.github.io/mlx/build/html/dev/extensions.html); [fast operations](https://github.com/ml-explore/mlx/blob/main/mlx/fast.cpp).

[R8] [MLX Metal SDPA source](https://github.com/ml-explore/mlx/blob/main/mlx/backend/metal/scaled_dot_product_attention.cpp).

[R9] [MLX-LM paged cache integration discussion](https://github.com/ml-explore/mlx-lm/issues/1849).

[R10] [Apple M5 MLX neural accelerators](https://machinelearning.apple.com/research/exploring-llms-mlx-m5); [Apple M5 announcement](https://www.apple.com/newsroom/2025/10/apple-unleashes-m5-the-next-big-leap-in-ai-performance-for-apple-silicon/).

All interface snippets are design pseudocode, not tested source. Pin exact upstream revisions and verify MLX C++ API overloads and supported GPU paths in milestone M0; current main-branch URLs may change.

---

## 14. RFC 0.2 implementation contracts (normative design)

These contracts govern the earlier architectural sketches. M2 evolves the typed internal ABI. M6 validates an SDK preview and freezes the public ABI after M8 provides real-device evidence. The snippets illustrate interfaces.

### 14.1 State ownership and cursor semantics

Use a single mutable engine owner; public API threads enqueue commands only. The backend execution owner owns actual device state and streams. The portable owner owns the logical state, request table, reservation ledger and cache metadata. Each plan captures an owned immutable metadata buffer (not a span into mutable request vectors). Handles are typed and scoped to an owning device/model/arena and include generation; the epoch identifies a particular submitted execution. External request ID is unique independently of slot reuse.

```cpp
struct Cursor {
    uint32_t prompt_len;
    uint32_t history_len;     // prompt + emitted/known generated token history
    uint32_t committed_kv;    // valid processed prefix, never includes tentative suffix
    uint32_t emitted;         // generated output events already committed to stream
};
enum class EmitPolicy : uint8_t { none, next_token, greedy_verify };
struct StepIntent {
    RequestKey key;          // index + generation
    uint64_t epoch;
    uint32_t prior_kv, query_count;
    EmitPolicy emit;
};
```

Invariant: `0 <= committed_kv <= history_len`, history includes sampled token that may still need processing, emitted count never decreases. History retained after preemption; cache may be invalidated and committed cursor reset (explicit replay state), but already emitted output must never repeat. Prompt of 5 tokens, chunks 2/2/1: C progresses 0→2→4→5, then first generated token emitted and H=6. Decode consumes token at position 5, commits C=6 and emits next token (H=7). Prefill/replay intermediate steps never sample. At replay frontier sample only when next new output is due; EOS/max length already terminal does not schedule further work. Empty prompt: reject or explicit BOS policy in model recipe. Max-new=0 terminates without generating. Stop handling distinguishes token commitment vs text rendering; buffered UTF-8/stop text does not alter model history unless an explicit API says so.

### 14.2 Execution transaction and completion protocol

```mermaid
stateDiagram-v2
    [*] --> Reserved
    Reserved --> Prepared: plan owns metadata + scratch
    Reserved --> Aborted: reservation failure/rollback
    Prepared --> Submitted: backend accepted + leases retained
    Prepared --> Aborted: never submitted / cancel
    Submitted --> Completed: real fence observed
    Submitted --> Quarantined: fatal device loss / completion unproven
    Completed --> Committed: success + validated result
    Completed --> Aborted: failure or cancelled
    Quarantined --> Aborted: safe device teardown established
    Committed --> [*]
    Aborted --> [*]
```

| Phase | Core responsibility | Backend responsibility |
|---|---|---|
| Reserve | Check budget, allocate logical state, lock private write ranges | Report conservative peak incremental bytes; reserve physical resources |
| Prepare | Build immutable batch and record expected cursor/epoch | Validate shape/layout, produce plan, bind scratch; no published state mutation |
| Submit | Increment leases before transfer; distinguish rejection from accepted execution | Return accepted event only when ownership contract established; error means no outstanding work or explicit event/quarantine |
| Completion | Match event/key/epoch, process result exactly once | Return pending / completed OK / completed error; completion means all affected writes and reads finished |
| Commit | Advance verified cursors, publish immutable pages, emit exactly once | Expose committed new state/selected result, release temporary workspace after fence |
| Abort | Release reservation, suppress emission, invalidate if state corrupted | Restore old state if guaranteed, else invalidate; drain/quarantine if fence unavailable |

Cancellation changes logical lifecycle immediately but physical release is deferred until actual fence. A slow consumer must not block scheduler, and must receive a terminal state even if token queue is full (separate terminal slot or out-of-band state). Device timeout is not completion. If no valid completion exists, quarantine allocations and stop admission until context destruction is proven safe; otherwise fail process/service per documented policy. Shutdown returns timeout rather than freeing live resources; caller retains engine until safe drain or controlled termination. No automatic replay of partially streamed requests after fatal error unless API explicitly implements resumability.

Commit is atomic at the logical owner. Before changing either live KV roots or the sequence cursor, validate completion identity, expected cursor, processed count against the reserved write range, and candidate layer count, shape and explicit KV dtype. Publish both together using a commit path that cannot fail after its first live mutation. Rejected results keep both unchanged when prior roots are known intact. For a backend-reported invalid state, explicitly invalidate touched state and follow the replay or terminal policy.

MLX lazy evaluation: evaluate cache state roots and selected output roots; worker completion signal only after supported synchronization confirms execution. `async_eval` enqueue return is not proof of completion. See [MLX transforms header](https://github.com/ml-explore/mlx/blob/main/mlx/transforms.h) and [custom extension API](https://ml-explore.github.io/mlx/build/html/dev/extensions.html). M0 determines supported fine-grained mechanism; baseline worker can synchronize conservatively.

### 14.3 Reservation ledger and UMA memory model

A budget is a contract over tracked allocations, not a promise that OS process footprint is exactly bounded. Track allocation identity and owning subsystem; a shared arena, mmap view or aliased tensor counts once. Separate committed resident bytes, additional pending peaks, and unallocated logical capacity. A page from a preallocated pool consumes occupancy, not another full page worth of resident bytes.

```cpp
struct MemoryEstimate {
    uint64_t extra_resident_bytes;    // new persistent allocations not already charged
    uint64_t extra_peak_temp_bytes;   // simultaneous staging / old+new / scratch
    uint64_t required_free_slots;     // logical pool occupancy, not bytes again
    uint64_t confidence_margin;
};
// reserve iff checked arithmetic passes both capacity and byte predicates.
```

Admission predicate: `charged_resident + reserved_incremental_peak + new_extra_resident + new_extra_peak_temp + margin <= configured_application_limit`. A backend may return a larger estimate before allocation; reject or reduce chunk, never knowingly exceed reservation. On successful completion update actual resident and release unused transient reservation; on abort release only physically freed charges. Retiring state remains charged until safe reclaim. Dense growth must include simultaneous old and new allocation. Load/unload uses same ledger. Reserve memory for plan buffers and optional overlap; compiled graph cache has independent byte/count cap and lease-aware eviction.

M2.04 carries these facts across the backend boundary through the
`ELLM_FEATURE_MEMORY_REPORT` extension of the telemetry operation (ADR 0004
§4.3): `quote_load` returns a bounded estimate before materialization,
`changes` reports ordered allocation/alias/retain/retire/physical-release
records keyed by backing identity and preserved until acknowledged, and
`sample` returns observations with explicit availability flags. Mock and
`cpu_ref` maintain an independent bounded live-allocation table; MLX reports
its modeled terms and a separately flagged reserved envelope for opaque
internals. OS footprint, pressure and swap remain independent signals.

MLX allocator counters describe MLX-managed allocations, not all OS memory. UMA footprint, pressure and swap observations are independent signals; do not naively sum counters with overlapping mappings. Separate native Metal resources tracked where outside MLX allocator. Internal hard cap is testable on mock; hardware process footprint threshold and pressure behavior separately measured. On pressure disable optional overlap/speculation, stop admission, evict inactive prefix, preempt safe low-priority session and replay if justified, else reject; use hysteresis to avoid thrashing. No silent swap/offload capacity claim on UMA or silent full-attention truncation.

### 14.4 Backend capability and typed ABI refinements

Two levels: device/SDK capabilities, then model-specific negotiated execution profile. A generic device supports a feature only if the loaded model, shape and layout also permit it. Mandatory ABI functions cover lifecycle, model load, state reservation, prepare/submit/complete, telemetry/drain; optional functions for page sharing/snapshot, copy, rollback, device sampling. Opaque state, contiguous state and paged state are distinct tagged alternatives; never place backend tensor pointer into a core descriptor. A vendor compiled graph may take only fixed shape profiles. Dense and paged cannot be swapped mid-session without explicit validated migration or replay.

Representative typed C header fragment (design, not final binary layout):

```c
#include <stdint.h>
typedef uint64_t ellm_handle;
typedef int32_t ellm_status;
typedef struct { uint32_t abi_version, struct_size; } ellm_header;
typedef struct { uint32_t slot, generation; } ellm_request_key;
typedef struct { uint64_t offset, length; } ellm_range;
typedef struct {
    ellm_header header;
    uint32_t state_mode, layout_id, dtype, max_batch;
    uint32_t max_context, max_query, page_span, feature_flags;
    uint64_t device_memory_limit;
} ellm_model_caps;
typedef struct {
    ellm_request_key request;
    uint64_t epoch;
    uint32_t prior_kv, query_count, emit_policy, reserved;
    ellm_range token_range, position_range, page_range, write_slot_range;
    ellm_handle sequence_state; // zero only when the negotiated layout allows it
} ellm_batch_item;
typedef struct {
    ellm_header header;
    ellm_handle model;
    uint32_t layout_id, mode;
    const ellm_batch_item* items; uint64_t item_count;
    const int32_t* tokens; uint64_t token_count;
    const uint32_t* positions; uint64_t position_count;
    const uint32_t* page_ids; uint64_t page_count;
    const uint32_t* write_slots; uint64_t slot_count;
} ellm_batch_desc;
typedef struct {
    ellm_header header;
    uint64_t resident_delta, temporary_peak, slots, margin;
} ellm_memory_estimate;
typedef struct {
    ellm_header header;
    uint32_t completion_state; // pending / completed_ok / completed_error
    int32_t operation_status;
    ellm_handle result; // backend-owned; typed read/release functions
} ellm_completion;
/* Examples of typed functions in the v1 function table */
ellm_status ellm_estimate(ellm_handle model, const ellm_batch_desc*, ellm_memory_estimate*);
ellm_status ellm_prepare(ellm_handle model, const ellm_batch_desc*, ellm_handle reservation, ellm_handle* plan);
ellm_status ellm_submit(ellm_handle plan, ellm_handle* event);
ellm_status ellm_poll(ellm_handle event, ellm_completion*);
```

Header/function names illustrative; M2 supplies actual complete table and enum constants, M6 validates the SDK preview and freezes the public ABI after M8 device feedback. Descriptors include struct size/version; fixed-width lengths, range bounds and checked casts, no STL, C++ exceptions, compiler-specific packing or cross-process serialization. All outputs caller-allocated or explicitly released by backend. A result descriptor must contain per-item key/epoch/processed count, selected logits or token result tagged by mode, state disposition (preserved/replaced/invalid) and optional telemetry. Poll call status is distinct from completion status and operation error. Backend copies descriptor on prepare or retains a lease until completion; cannot use pointers after release. Explicit release by kind or validated generic release; module cannot unload while any device/model/state/plan/event/result/callback lives. Default API single submission owner; thread-safe exceptions explicitly documented. Host registration callback accepts immutable descriptor and validates version/ID, explicit trusted path only. See M6 for SDK acceptance. This fragment complements, and supersedes incompatible void-pointer examples in §8.2.

### 14.5 Dense and paged execution gates

The dense reference uses bounded contiguous per-session arrays. Compatible batches require explicit padding masks and copy accounting. Advertised mixed execution, ragged execution, and snapshots each require their own evidence. For `paged-stable`, the backend owns physical pages, passes direct decode from noncontiguous page tables, and writes only reserved private slots. The M4 gate excludes full-context reconstruction and arena-sized copies during decode. A prefill-only bridge may reconstruct history inside an explicit peak reservation and is reported as bridged prefill. Full-model evidence must attribute both data movement and waits across MLX/Metal. Verify Apple M5 acceleration on the pinned kernel and SDK. [Apple MLX/M5](https://machinelearning.apple.com/research/exploring-llms-mlx-m5)

Trie match at most `floor((p-1)/P)*P` processed tokens for p≥1 if no separately validated logits cache. Shared pages immutable; private partial tail; exact token comparison and namespace. Namespace includes model/weight identity, layout and arena, dtype/quant format, positional/mask semantics, tokenizer/template semantics, authorized isolation domain. Retain tree ownership and sequence ownership independently; evict leaf reference only, actual page reclaimed when all refs and in-flight leases zero. Match/reused/replayed token metrics distinct. No tentative prefix publication. Dense snapshot reuse, if separately implemented, reports duplicated memory and is not paged sharing.

### 14.6 Scheduling and asynchronous pipeline limits

Baseline one command in flight, owner may handle independent ingress and cancellations. Next plan preparation can overlap only independent work or metadata that does not depend on sampled next token. No same-sequence speculative submission without explicit backend dependency capability. One prepared plan cap initially; two in-flight only for disjoint state and measured capability, with additional scratch budget and completion reordering tests. A plan's reservation/leases survive until true completion. Device-side sampling is optional, greedy first; per-request RNG independent of batch order. Cost model lookup keyed by hardware/model/backend revision, context and query length, dtype/layout, shape bucket, padding and mode; unknown profile uses conservative caps. Predicted time target is advisory. Fairness under feasible loads; no guaranteed SLO during overload. Optional speculation uses private tentative state, target verification and exact greedy frontier semantics; stochastic exact sampling separate feature.

### 14.7 Error, replay and observability contract

Required statuses: invalid argument/model, unsupported capability, resource exhausted/backpressure, cancelled, deadline exceeded, device lost, internal invariant, I/O error, pending/timeout as appropriate. Do not use generic success for an asynchronous operation merely queued. Trace per-step plan epoch, request generation, cursor before/after, resource reservation deltas, completion disposition, selected path and timings; default omit prompt/token IDs and raw private cache keys. Deterministic virtual-clock replay on mock; real-device performance not inferred from mock. Benchmark frozen workload and SLO; TTFT from API arrival, ITL measured per emitted token, goodput counts SLO-compliant requests per elapsed time. Attach actual source/SDK lock, summary evidence (with the raw snapshot commit for pruned raw data), sample counts and deviations. No hardware test marked PASS when not run.

### 14.8 Product profiles and operating envelope

| Profile | Supported surface | Qualification dependencies |
|---|---|---|
| `dense-stable` | Native library and CLI, dense single-sequence execution, bounded admission/cancel/drain, installed CMake consumer | M0, M1 including M1.09 (also M1.10 for Qwen3), M2, batch-1 M5, profile-specific M7 |
| `serve-stable` | Dense embedded contract plus compatible continuous batching, chunked prefill, local HTTP streaming, readiness and metrics | Dense gates plus M3, concurrent M5 and serving M7 |
| `paged-stable` | Serving contract with direct paged decode and exact, isolated shared-prefix reuse | Serving gates plus M4 and paged M5/M7 |

M2 owns the supported embedding API and internal backend contract. M6's public plugin SDK, `vendor-ready` conformance and `spec-experimental` are independent capabilities. Freeze the public backend ABI after learning from a real second backend. Stable embedded and serving builds may use built-in backends. An independently safe paged path can be offered as `paged-experimental` while its stable performance evidence is pending.

**Native Qwen CLI (FR-07).** On Apple silicon the installed `edgellm generate --model <snapshot> --prompt <text> --max-new-tokens 256 --text` must work offline against an unmodified local snapshot. Require Qwen2.5-1.5B-Instruct for the dense profile and its descendants. Qualify Qwen3-4B independently through the same command. A release claiming both must pass both rows. A Qwen3 failure blocks that model and remains visible on a Qwen2.5-only release. It must never trigger a fallback.

The CLI resolves pinned model files by content and owns text conversion. The portable engine receives token IDs and returns token and terminal events. The Apple backend runs native MLX with the negotiated model and KV dtype. Compare the M1 direct result, M2.06 engine path and M7.05 relocated installation against the same locked oracle. Require exact input and generated IDs, rendered UTF-8 and finish reason. [ADR 0007](../../adr/0007-native-qwen-text.md) defines file verification, text policy and ownership.

**Serving contract.** Keep HTTP and serialization outside the portable library. The local daemon supports `GET /v1/models`, `POST /v1/chat/completions` with documented SSE streaming, `GET /health/ready` and `GET /metrics`. Pin supported request fields, templates, finish reasons, usage, and error behavior. Bound request body, parsing/tokenization work, queue bytes, deadlines and stream buffers. Report transient admission limits as HTTP 429 and unavailable/draining state as 503 before streaming. After streaming starts, report a terminal outcome when the connection permits it and record disconnects in engine accounting. A stalled or disconnected client never owns device leases. Bind loopback by default. Shared deployments require auth/TLS at the deployment boundary and isolation derived from authenticated identity. Client-provided session IDs cannot grant cross-domain reuse. JSON schema constraints and model-specific tool-call streaming require separate conformance if offered.

**Device lifecycle and metrics.** Readiness requires a verified loaded model and available execution context. It drops on drain, fatal device failure, or reload. A replacement may coexist with the old model only with a combined peak reservation. Otherwise drain and unload first. An unresolved fence quarantines leases and closes admission. A supervised daemon may terminate and restart with a clean context after its drain timeout. Metrics expose queue and stream outcomes, TTFT/ITL, preemption/recompute, reused tokens, internal resident and reserved bytes, process footprint and backend faults using bounded labels. Keep prompt data and request-unique labels out of aggregate telemetry.

**Qualification.** Freeze finite numerical limits per target/profile before tuning. Record package size excluding model weights, startup to readiness, idle/ready/peak process footprint, post-unload footprint and convergence time, and app-owned memory cap. For interactive and serving tiers also freeze TTFT ceilings by prompt class and a per-request P95 ITL ceiling for multi-token output. For serving, add sustained offered load, minimum SLO attainment across all eligible arrivals, a rejection budget, and overload recovery time. The M0 reference-derived thresholds remain regression fixtures. Keep absolute qualification separate from same-format MLX-LM A/B and the pinned same-host vLLM Metal comparison. Fixtures, requirements and scoring are defined in [ADR 0006](../../adr/0006-benchmark.md). Publish capacity as tested tuples with weights, live KV, reserved peaks and reclaim behavior. For dense full attention, raw unshared KV bytes per token are `2 × layers × KV heads × head dimension × element bytes`. At 16,384 tokens per session in FP16/BF16, the pinned Qwen2.5-1.5B shape needs 448 MiB of KV per session and the Qwen3-4B shape needs 2.25 GiB. Eight independent sessions need 3.5 GiB and 18 GiB respectively, before weights, scratch, fragmentation and old/new growth peaks. Verify the installed operating envelope on each physical RAM tier.

## 15. Requirements-to-milestone traceability

| Requirement | Implementation work packages | Acceptance |
|---|---|---|
| FR-01 model load | M0.03, M1.01–04, M1.07 | verified config/weights, layer and logits parity |
| FR-02 request lifecycle | M1.06, M2.01/03/06, M3.06 | bounded ingress/output, cancellation, streaming, drain |
| FR-03 scheduler | M3.01–05, M5.06 | chunk/batch parity, token and memory budget, cost profile |
| FR-04 memory/cache | M1.06, M2.04, M4.01–06 | atomic commit, ledger and fence invariants; direct paging and exact prefix reuse for `paged-stable` |
| FR-05 backend SDK | M2.02/06, M6.01–04, M8 | installed built-in engine; public plugin conformance and real second-backend validation for ABI freeze |
| FR-06 quantization | M0.02, M1.02/04, M5.05 | same-format parity, no silent dequant/precision fallback |
| FR-07 native Qwen CLI | M0.03, M1.09, M1.10, M2.06, M7.01/05 | pinned snapshots, per-model oracle parity, Python-free installed text and ID paths |
| NFR-01 dependencies | M0.01, M2.06, M7.05 | no Python or accelerator headers in core; clean install |
| NFR-02 bounded resources | M2.01/04/05, M7.03 | queue caps, reserve/rollback, pressure and soak |
| NFR-03 performance | M0.04, M1.07, M3.06, M5.06, M7.04/05 | matched baselines, frozen absolute latency and footprint limits, operating envelope |
| NFR-04 explicit semantics | M1.01/05/06, M2.02, M6.04 if SDK ships, M7.02 | capability and error tests, no hidden changes |
| NFR-05 replay | M2.05, M3.05/06, M7.04 | deterministic mock trace, raw performance evidence |
| §14.8 serving and operations | M3.06, M7.01–06 | client conformance, bounded telemetry, supervised recovery and profile-specific release decision |
