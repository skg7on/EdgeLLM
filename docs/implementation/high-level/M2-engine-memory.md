# M2 — Portable engine, lifecycle and memory governance

**Weeks 5–6 | Required | Depends M1 correctness and M0 ADRs | A core, B adapter, C tests**

Goal: turn native execution into a bounded asynchronous service. Keep single outstanding device command initially; batching policy in M3. Establish lifecycle correctness before optimizing.

## M2.01 — Request table, event loop and ingress (A)

**Targets:** `src/runtime/{engine,request_table,event_loop,queue}.cpp`, `include/edgellm/engine.hpp`.

Use preallocated request slots with index+generation and unique externally visible request IDs; avoid handle reuse until generation advances; handle exhaustion/wrap explicitly. One `std::jthread` owns mutable state, command ingress via bounded mutex/condition-variable queue; queue byte as well as count limits. `submit` validates limits before enqueue, returns accepted vs backpressure. `poll` consumes bounded per-request output, handles timeout vs terminal result; reserve terminal event capacity independent of token backlog. `cancel`/deadline signals must not be dropped when ingress full (out-of-band flag or priority mailbox). No scheduler blocking on output readers; slow reader policy cancel or reject with visible terminal status. Use monotonic clock, optional injected virtual clock. Implement explicit lifecycle transition table and idempotent terminal handling. Handle client destruction and stop separately from device release. Never hold queue lock while calling backend.

**T-M2-01:** lifecycle transition table exhaustive, invalid transition rejects; submit/cancel race, duplicate cancel, queue full, slow reader, max new zero, deadline in every state, engine shutdown with blocked consumers. Seeded deterministic event replay. No thread per request.

## M2.02 — Backend contract and registry (A/B; M0.06)

**Targets:** `include/edgellm/backend/{abi.h,cpp_adapter.hpp}`, `src/execution/{registry,capabilities}.cpp`, `backends/{mock,mlx,cpu_ref}/registration.cpp`.

Implement typed versioned POD descriptors and status enums (architecture §14). Registry owns factories, reject duplicate IDs/invalid descriptors, select by explicit ID and capability intersection. Built-in registration explicit generated list; compile MLX only on Apple. Probe device then load model then negotiate model-specific limits; if capability requested but unsupported fail or explicit declared fallback. Backend returns actual layout and memory estimate, not host assuming tensors. Distinguish queued vs completed event, status vs device operation error; acquire/release handles typed by kind and owner. RAII wrappers move-only, no exceptions through C ABI, allocator release on allocating side. Dynamic loader implementation deferred M6 but interface used now. CPU-ref and mock implement same required contract; tiny model CPU reference supports only explicit limits.

**T-M2-02:** no core includes MLX; static registration Linux/native mac; duplicate/unknown backend, unsupported dtype/context/mode, mismatched struct size/version and wrong-kind handle tests; mock and CPU tiny execution through same adapter.

## M2.03 — Completion adapter and transactional state (B/A; M2.01–02)

**Targets:** `src/execution/{plan,reservation,completion}.cpp`, `backends/mlx/runtime/{executor,events}.cpp`, `src/state/sequence_state.cpp`.

Use immutable owned plan buffer (metadata spans valid through completion), generation/epoch identity and reserved state handles. Reserve → prepare → submit → completion → commit/abort. Submit success means backend owns execution leases until a real fence, not success of computation; poll returns Pending, CompleteOK, CompleteError. Baseline MLX worker may call eval/sync on owner thread and signal after materialization; never treat async_eval return as fence. Allow scheduler to handle ingress while worker busy. Keep old dense roots alive until completion; if kernel mutates published state and fails, invalidate/replay from verified history. Cancellation while in flight suppresses emission and waits for completion; device loss blocks admission and quarantines affected state until verified context destruction. Completion validates generation/epoch and expected number of processed tokens; duplicate/stale result ignored only if matching lease already resolved, otherwise fatal invariant. No release before device completion.

**T-M2-03:** delayed fence, cancel before/after submit, submit failure, failure after partial writes, duplicate completion, stale handle, wrong epoch, shutdown during execution, device lost; assert no premature reuse and no double terminal. Fault injection at each transaction transition.

## M2.04 — Budget governor and reservation ledger (A/B; M2.02–03)

**Targets:** `src/state/{budget_governor,ledger,allocator}.cpp`, `backends/mlx/runtime/memory.cpp`.

Separate hard logical budget from OS process footprint observations. Track unique resident allocations W/K/X/H/A and pending peak deltas; preallocated pool charged once, logical page occupancy does not double count arena. Include simultaneous old/new dense arrays, graph cache, command metadata, readback and transient model load; use checked arithmetic, no negative deltas. Backend estimates additional peak before prepare, returns actual reservation token; planner may retry smaller chunk if rejected. Account reserved and retiring storage until physical reclaim. Poll MLX active/cache/peak and separate native Metal allocations; OS footprint/pressure/swap are independent observability, not summed with overlapping UMA counters. On pressure: stop admission, evict inactive cache if any, shrink optional scratch, preempt only no-inflight request with retained history; dense cache free after fence; otherwise reject. No implicit context truncation or OS-wide memory guarantee.

**T-M2-04:** exact budget boundary and overflow, double-count regression, two simultaneous reservation attempts, rollback on prepare/submit error, dense growth peak, backend allocation greater than estimate, pressure recovery, allocation counters plateau. Mock hard limit never exceeded; real footprint deviations reported and admission stops according to policy.

## M2.05 — Mock backend, deterministic trace and property tests (C; M2.01–04)

**Targets:** `backends/mock/{clock,executor,memory,faults}.cpp`, `tests/property/lifecycle.cpp`, `tools/trace_replay/`.

Virtual clock, programmable durations based on query/context/batch, finite device memory, scripted OOM, lost device, delayed/reordered completion, wrong metadata. Deterministic token function or tiny CPU reference fixture; fake backend not performance evidence. Generate at least 100k seeded lifecycle operations covering submit, cancel, reserve, preempt, complete, fail, reclaim, stop. Check invariants after each step, record minimal reproducible failing seed/trace. Separate scheduler events from tokens in default logs; anonymize request/namespace. Trace schema includes event seq, monotonic time, request generation, plan epoch, resource deltas and terminal state.

**T-M2-05:** zero invariant failures across fixed seed set and random nightly seed; ASan/UBSan, TSan on native CPU/mock separately; deterministic replay produces same state transitions with injected clock. No leaked live handles after drain.

## M2.06 — ARM64 portability and embedding API (A/B/C, M2.01–05 and M1 model controls)

Build/test on native Linux ARM64 with MLX disabled; verify dependency closure and C++20 compiler baseline. Provide embedded example creating engine, loading model, submitting token IDs, polling and cancellation; CLI uses engine rather than direct backend after parity. Test graceful shutdown timeout: return timeout without freeing live GPU state, retain engine until drain or explicit device destruction with proof; process termination policy documented. Publish minimal headers and CMake export. Avoid mandatory server/network dependency.

Require the installed CLI to route prompt and token-ID requests through the engine. Compare Qwen2.5 FP16 against M1.09 and Qwen3-4B BF16 against M1.10. Verify the actual MLX profile and reject mismatches before generation. Keep tiny CPU/mock coverage on Linux ARM64.

**T-M2-06** requires a downstream CMake consumer, native Linux CPU-reference tiny generation and 100 mock init/shutdown cycles. Record real-device cycle counts separately. Require `T-M2-06.qwen25` and `T-M2-06.qwen3` for their respective models, including exact IDs, UTF-8 bytes, one terminal event and bounded cancellation and drain. Defer performance claims to M3/M5.

### Gate M2

All mandatory lifecycle/ledger/conformance tests pass; 100k events no invariant violation; native ARM64 Linux core build and tiny CPU run; real MLX engine path works; no unbounded queue or premature release. Deliver API contract, trace schema, sanitizer reports, fault evidence, footprint sample and ADRs. If actual Mac completion primitive not validated, use conservative synchronous worker; no overlap claim.
