# M6 — Backend SDK, independent registration and optional speculation

**Independent SDK and speculation track | Preview depends on M2, public freeze follows M8 | A ABI, B external adapter, C conformance**

Goal: demonstrate that a new accelerator can register and execute without modifying the core scheduler. A real vendor NPU is not available yet; use independent mock and CPU reference plus graph-only SDK simulation to validate contract. Do not claim actual NPU portability beyond tested backends.

## M6.01 — Exercise the SDK contract before v1 freeze (A; M2.02)

**Targets:** `include/edgellm/backend/abi.h`, `sdk/`, `docs/backend-sdk.md`.

Replace all illustrative void descriptors with typed POD, fixed-width fields and version/size prefix; explicit pointer+count, lifetime, alignment and struct packing rules (native platform ABI, no cross-machine serialization). Major mismatch reject, minor extensions negotiated by size/capability, mandatory function pointer checks; no C++ exceptions or STL crossing boundary. Define handle kinds, device/model ownership, release ordering, event state, result ownership and error details. Provide C and C++ examples; C++ adapter maps to move-only RAII and catches all exceptions at boundary. Host callback table for logging and optional allocation with versioned context; only documented callback threads, no reentrant scheduler mutation. Capability query per device and model, plan memory estimates, dense/opaque/paged descriptors, explicit layout IDs, queue semantics, cancellation and drain. Define SDK version, license, supported compiler/OS/architecture; ABI not advertised stable beyond documented v1 fields. Add ABI snapshot sizeof/offsetof tests on supported platforms.

**T-M6-01:** C11 and C++20 downstream compilation, ABI layout tests, missing/extended/mismatched descriptors, null pointers and invalid lengths, release wrong-kind/owner, exception converted to status; baseline core built without SDK implementation headers.

## M6.02 — Self-registering dynamic plugin loader (A/B; M6.01)

**Targets:** `src/execution/plugin_loader.cpp`, `backends/vendor_template/`, `tests/conformance/plugin_loader.cpp`.

Load trusted explicit absolute paths (macOS dylib/Linux so), resolve single exported `ellm_register_backend_v1`, validate descriptor and register ID/factory. Reject duplicate IDs; no global constructors required. Keep loader/module reference counted by open devices/models/states/plans/events; prohibit unload until all handles and callbacks drain. Treat plugins as trusted native code, not isolation; no auto-download/scanning arbitrary paths. Static vendor integration via generated registrar uses same contract. Document dependency/runtime search paths, architecture mismatch, signing where required and symbol visibility. Build external mock in separate CMake project against installed SDK, not core sources; register and run tiny deterministic generation through engine; prove no scheduler source change. Test registration callback failure and plugin unload errors.

**T-M6-02:** external build + load on ARM64 macOS/Linux, duplicate ID, missing symbol, ABI mismatch, wrong architecture, failure mid-open, unload with live event rejected, correct unload after drain; static equivalent test.

## M6.03 — Graph-only and optional CPU backend examples (B/C; M6.01–02)

**Targets:** `backends/vendor_template/{graph_only,capabilities}.cpp`, `backends/cpu_ref/`, `docs/vendor-porting-checklist.md`.

Simulate fixed prefill profiles (e.g. 128/512) and decode B=1/2, opaque session cache handles, no snapshot/page sharing, bounded device arena, async events with delayed completion. Planner chooses supported profile and explicitly pads/masks if semantics validated; rejects unsupported shape otherwise. Expose memory estimate, actual accounting, device error and context reset. Demonstrate no radix lookup against opaque state unless capability supports exact snapshot reuse. Keep CPU-ref tiny correctness backend; optional NEON microkernel prototype separate from production claim, runtime CPU feature detection (NEON on ARM64, SVE2 only when detected). Future vendor checklist covers compiler graph import, quant format, activation/KV representation, DMA/cache coherence, scratch, stream/event, graph profiles, packaging and numerical verification. Real SDK details become M8 ADRs.

**T-M6-03:** same engine runs independent graph-only mock; unsupported mixed mode/paging/rollback reject explicitly; no backend-specific conditions in scheduler (only capabilities); CPU-ref tiny parity; report backend limits.

## M6.04 — Common backend conformance suite (C; M6.01–03)

**Targets:** `tests/conformance/{device,model,state,plan,event,memory,errors}.cpp`, `sdk/conformance/`.

Parameterize tests by capabilities: mandatory probe/open/load/reserve/prepare/submit/complete/release/drain/telemetry; optional dense batch, chunk, paged state, snapshots, speculative rollback, device sampling. Explicit skip reason for unsupported optional, failure if advertised capability cannot execute. Inject malformed descriptor, wrong layout, stale handle, over-budget allocation, prepare and submit failure, cancellation with no device cancel, delayed/duplicate completion, device lost, shutdown timeout. For real backend use supported fault injection or controlled invalid requests; do not fabricate GPU device loss. Run in independent SDK consumer; publish JSON capability and gate matrix. Validate no callback after unload, no leaked live handles, no exception crosses boundary.

**T-M6-04:** all mandatory tests for MLX stable, mock, CPU-ref and independent plugin pass; optional tests pass or capability absent; native ARM64 Linux and macOS evidence. Actual second-vendor NPU remains NOT_RUN until M8.

## M6.05 — Optional greedy n-gram speculation (A/B/C; M4 optional, M2 transactions)

**Targets:** `src/scheduler/speculative.cpp`, `src/state/tentative.cpp`, `backends/mlx/model/verify.cpp`.

Only if stable baseline and state rollback contract pass. N-gram propose k from known history, cap draft length and tentative memory, no extra model residency. Target verifies using teacher-forced sequence: existing pending input plus candidates; each logits row predicts next token (avoid off-by-one). In greedy mode accept matching candidate prefix until first mismatch; sample correction at mismatch or bonus after all accepted, respect EOS/output cap. Commit only KV positions corresponding to processed verified inputs; last emitted correction/bonus may remain pending and not committed. Rejected K/V suffix invalidated or private tentative pages released only after fence; never publish tentative radix nodes. Dense backend may retain old root and commit slice only if measured safe; opaque no rollback -> unsupported. Record proposal/accepted/committed counts, verification time, scratch, benefit; disable when queue pressure or low acceptance. Stochastic exact speculative sampling (acceptance based on target/draft probability and residual sampling) is explicitly deferred; greedy-only feature flag.

**T-M6-05:** compare exact greedy output with baseline for all-accept, reject first/middle/last, EOS in proposal, output limit, rollback on cancel and OOM; randomized token cursor parity; no cache publication of rejected tokens; measure latency and throughput vs matched baseline for high/low acceptance and B=1/4. Enable experimental only if correct and repeatable benefit; otherwise off.

### Gate M6

Qualify the independent plugin and graph-only adapter against the preview contract. Feed the preview to M8 and rerun ABI and consumer gates after real hardware validates memory, completion, state, and recovery semantics. The public ABI and vendor-ready profile depend on that proof. The built-in embedded and serving profiles qualify separately. Greedy speculation stays independently gated.
