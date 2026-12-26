# EdgeLLM Runtime — Detailed implementation plan M0–M7

**RFC 0.3 | 2026-12-06 | Engineering design and acceptance plan**

This edition mirrors the execution guide and eight milestone outlines. The [detailed plans](../../implementation/detailed/README.md) govern implementation. [Architecture §14](02-detailed-architecture.md#14-rfc-02-implementation-contracts-normative-design) governs the product and execution contracts.

## Contents

- 00-execution-guide
- M0-feasibility
- M1-native-inference
- M2-engine-memory
- M3-scheduler-batching
- M4-paged-radix
- M5-performance-runtime
- M6-backend-sdk
- M7-release-qualification

---

# EdgeLLM implementation execution guide

**Design revision 0.3 | 2026-12-06 | Companion to architecture RFC 0.3**

## How to use this plan

Each milestone has ordered work packages (WP). A WP is the unit of implementation and review; IDs also identify acceptance evidence. File paths are proposed repository targets, not existing source files. A package is done only when implementation, tests, failure behavior, documentation and evidence are merged. Tests named below are proposed test cases. No milestone is marked complete by this document. M0 locks dependency revisions and validates the proposed APIs; code examples are design pseudocode until compiled. Profile exit evidence determines delivery order.

| Milestone | Output | Release use |
|---|---|---|
| M0 | Feasibility, locks and regression reference | All stable profiles |
| M1 | Qwen2.5 and Qwen3-4B text and token IDs, atomic dense KV and installed CLI | Qwen2.5 required for stable Mac profiles, separate Qwen3 qualification |
| M2 | Embedding, lifecycle, budget, built-in conformance and engine-backed CLI | All stable profiles |
| M3 | Compatible batching, chunking, local daemon and service benchmarks | Serving profiles |
| M4 | Direct pages and exact prefix sharing | Paged stable |
| M5 | Matched benchmarks and profile-directed optimization | Run relevant cases per profile |
| M6 | SDK preview/conformance and optional speculation | Independent capabilities. Public ABI freeze follows M8 |
| M7 | Installed package and operating envelope | Run per candidate and profile |

The embedded sequence is M0 → M1 → M2 → batch-1 M5 → M7. The dense service adds M3 and concurrent M5/M7. The paged service adds M4 and paged M5/M7. Linux ARM64 qualifies the portable embedding path and reference backends. Real NPU qualification uses an actual device and SDK in M8.

## Issue format and evidence

Every work package becomes one epic with narrow PRs (typically schema/interface, implementation, unit tests, integration, performance). An agent implementing a WP must read the architecture and predecessor ADRs, identify exact files it will change, add failing tests or golden fixtures first, make the smallest implementation, run relevant tests, and attach a short evidence report. No fabricated output; unavailable hardware is `NOT_RUN`, not `PASS`. Separate new capability from performance claims. Review device lifetime changes with the backend owner.

```yaml
id: M3.04
status: planned # planned / ready / in_progress / blocked / verified
requires: [M3.01, M3.03]
owner: runtime
contracts: [BatchIR, Reservation, ExecutionResult]
acceptance: [T-M3-04]
evidence: artifacts/M3/M3.04/
feature_gate: dense_batch
```

## Common test and evidence convention

- `tests/unit`: no hardware, pure C++ invariants; `tests/property`: seeded randomized operations with replay; `tests/conformance`: same tests against each backend; `tests/golden`: exact input tokens and numeric reference; `tests/integration`: CLI/engine and real device; `tests/perf`: opt-in hardware; `tests/fault`: mock failure injection.
- Each golden fixture stores model revision, configuration digest, tokenizer revision, dtype, quantization mode/group, input IDs, selected layer tensors and reference logits, tolerance and top-1 margin. Use small synthetic weights checked in; larger checkpoints and fixtures fetched locally using hashes and license-aware manifest. No model weights in release archives.
- Proposed CMake presets: `macos-arm64-debug`, `macos-arm64-release`, `linux-arm64-debug`, `linux-arm64-release`, `linux-arm64-asan`, `linux-arm64-tsan`; ASan/UBSan and TSan separately, not conflated with GPU validation. CTest labels `unit`, `property`, `conformance`, `golden`, `mlx`, `perf`, `soak`. Actual presets delivered in M0/M2.
- Evidence directory `artifacts/Mx/` contains config lock, environment JSON, test summary, structured result summaries, profiler trace reference, deviations.md, gate.json. Keep only the most important summary evidence; prune raw logs, verbose traces, inventories and environment dumps once summarized, recording the raw snapshot commit and reproduction commands so they remain retrievable from git history. Gate states `PASS`, `FAIL`, `NOT_RUN`, `N/A` (only optional capability, explanation required). Record git commit, seed, commands and timestamp. A mandatory gate cannot pass on `NOT_RUN`.
- Store test budgets in `configs/test_profiles/*.json`; reject integer overflow/invalid context before allocation. Test small caps to reliably force pressure; avoid forcing OS-wide OOM. Never rely on swap to pass.

## Definition of Done (all milestones)

1. Builds on required targets with C++20; no Python runtime dependency, no MLX header in core.
2. Capability gating, error propagation, cancellation and buffer ownership tested for new paths.
3. No undocumented changes in dtype, context, prompt handling or sampling semantics.
4. Unit and integration tests pass, or report explicit unresolved mandatory failure; experimental capability default off.
5. Performance changes have matched baseline, summarized measurements (with the raw snapshot commit), thermal/precision/cache controls, and rollback switch.
6. Architecture changes reflected in ADR and architecture document; update public interface comments and capability matrix.

## Benchmark contract

Use identical checkpoint revision/quant format and input token IDs, fixed generated length (test mode ignores EOS consistently), same KV precision, sampling policy and warm/cold cache conditions. Preserve the M0 workload and reference-derived SLO locks. Freeze separate absolute product limits and a load sweep before tuning. If a harness changes, record the decision and rerun affected baselines. Use a warmup plus at least 10 independent measured runs for batch-1; for concurrency use at least five trace replays and sufficient requests/tokens for percentiles (report sample count and uncertainty; aim ≥1000 requests for P99 TTFT). Report median plus spread; increase repetitions for noisy results. Report cold load and compile separately. P99 not meaningful from a handful of samples. Record thermal state/power mode and randomized alternating A/B order when feasible.

TTFT = first emitted token timestamp minus admission API arrival (also report queue and prefill separately). ITL = interval between emitted tokens of a request; TPOT = (last−first)/(output_count−1) for ≥2 tokens. Goodput = count of requests meeting both frozen TTFT and per-request ITL/TPOT SLO per elapsed wall second; define which per-request latency statistic and SLO in profile. Include rejected/cancelled requests separately; no silent denominator changes. Record input/output lengths, seed, timestamp, max active sessions, token budget, cache hits, memory measurements and dropped trace records. For pure GPU timing distinguish submit, device execution when available, and completion observed; do not subtract asynchronous host intervals as if they were GPU timings.

## Release profiles

- `dense-stable` qualifies the native library and CLI with dense single-sequence execution and an installed embedding consumer.
- `serve-stable` adds compatible batching, chunked prefill, local streaming, readiness, metrics and service SLOs.
- `paged-stable` additionally requires M4 direct decode and exact isolated prefix sharing. Safe paging pending performance qualification can be `paged-experimental`.
- `spec-experimental` requires greedy rollback conformance and measured benefit.
- `vendor-ready` is the separately qualified backend SDK. M8 real-device contract evidence precedes the public ABI freeze.

See the [roadmap](./03-implementation-roadmap.md), [architecture](./02-detailed-architecture.md#148-product-profiles-and-operating-envelope), [benchmark ADR](../../adr/0006-benchmark.md) and [detailed plans](../../implementation/detailed/README.md).

---

# M0 — Feasibility, repository foundation and reference lock

**Week 1 | Required | Predecessor: none | Owners: A runtime, B MLX, C validation**

Goal: remove assumptions about native MLX deployment, checkpoint semantics and physical cache interoperability before investing in runtime abstraction. Do not build a production scheduler during this spike.

## M0.01 — Repository and reproducible build (A)

**Targets:** `CMakeLists.txt`, `CMakePresets.json`, `cmake/Dependencies.cmake`, `cmake/Platform.cmake`, `ci/`, `docs/adr/0001-platform.md`.

1. Create core static library, CLI, mock and optional MLX targets. Enforce `cxx_std_20`, no extensions, private accelerator include paths. Set Apple deployment target from tested SDK, not guessed. Compile a minimal C11 translation unit including ABI header.
2. Pin MLX tag AND resolved commit; record MLX-LM, model artifact SHA/revision, compiler, CMake, Xcode, macOS, GPU SKU/RAM. Use lock manifest and reproducible checkout instructions; do not chase main mid-milestone.
3. Verify macOS ARM64 native link, runtime library/metallib discovery from non-build working directory, optional MLX disabled path; establish native Linux ARM64 CI or clearly label emulated build.
4. Configure CTest, warnings, sanitizer options, `clang-format` and optional clang-tidy. Build offline after dependencies cached. Separate Python tooling environment from runtime.

**T-M0-01:** clean configure/build/test with MLX on and off; core include audit; `otool -L`/Linux linkage checks; installed smoke executable; C header compiles; no Python library import/link at runtime. Evidence: lockfile, build logs and `environment.json`.

## M0.02 — MLX C++ operation feasibility (B; after M0.01)

**Targets:** `spikes/mlx/{ops,async,memory}.cpp`, `docs/adr/0002-mlx-api.md`, `artifacts/M0/mlx_api_matrix.json`.

Implement microprograms for float matmul, affine quantized matmul (one matrix with independently decoded scalar reference), embedding gather, RMSNorm, RoPE with nonzero positions, GQA SDPA with explicit causal offset, logits selection and `eval`/`async_eval`. Inspect pinned `mlx/ops.h`, `fast.h`, `transforms.h`, `memory.h`; use exact overloads from checkout. Test B=1 and B>1, Q=1 and Q>1, multiple context lengths and dtypes; record actual fallback and GPU path, not just API success. Compare outputs with Python oracle (offline only). Build and execute a documented custom extension allocating output correctly. Confirm metallib installation.

Investigate memory: warmup, allocate, materialize, free, allocator cache, peak; compare MLX counters vs OS process footprint; record unified-memory caveat. Evaluate lazy graph with all K/V roots retained; confirm safe release only after execution. Measure host time of async call, later synchronization and result readback separately. Use one device-owner thread; test whether completion mechanism safely identifies actual completion. If only whole-stream sync available, choose conservative worker adapter. Record no assumed native CUDA Graph equivalent.

**T-M0-02:** all selected operations execute and compare against oracle; error paths typed; correct teardown after async work; telemetry samples; capability matrix per op/dtype/shape. M5 GPU neural accelerator selection is a profiling question, not inferred from M5 brand. Apple M5 MLX research describes matrix acceleration; verify selected kernel on target.

## M0.03 — Model and tokenizer reference (C/B; after M0.01)

**Targets:** `tools/oracle/export_fixture.py`, `tools/convert/lock_model.py`, `fixtures/manifests/`, `docs/model-support.md`.

Pin a Qwen2.5-1.5B-Instruct MLX affine 4-bit checkpoint as first real model and Qwen3-4B as optimization model; select actual revisions from accessible repositories. Preserve safetensors shards, config, tokenizer files, quant group/scale/bias dtype, tied weights, vocabulary and stop IDs. Verify shard hashes and license. Generate synthetic tiny decoder fixture with deterministic seed and same mathematical operators. Export input IDs, embedding, layer norm, q/k after rotary, attention output, residual, FFN, final logits and cache slices at prefill and first 2–3 decode steps. Select small slices to avoid bloating fixtures. Include Unicode/multilingual, whitespace, special IDs, empty/BOS, maximum shape and nonzero position. Export top-1 margins and establish dtype tolerance using reference repeatability; lock before M1 acceptance. Tokenizer adapter must use matching normalization/added tokens; token-ID interface is mandatory even if text adapter delayed.

**T-M0-03:** independently regenerate tiny fixture and check hashes; run oracle on real selected model; manifest includes every tensor or explicitly tied alias; no missing/reordered tokens. Fixture storage path and offline acquisition instructions verified.

## M0.04 — Baseline and trace profile freeze (C; after M0.03)

**Targets:** `tools/bench/run_reference.py`, `configs/bench/{interactive,mixed,prefix,pressure}.json`, `tools/bench/schema.json`.

Run matched MLX-LM single-request and batch/server benchmark (read pinned APIs and use equivalent generation mode). Measure 512/128 and 2K/256 input/output, 4K and 8K context if memory admits, batch/concurrency 1/2/4; save exact token IDs and generated counts. Separate cold load, first compile, warm TTFT, steady decode, wall end-to-end. Fix seed, temperature/greedy, EOS handling, cache resets, KV dtype and sample counts. Define mixed-arrival trace (short decode sessions plus large prompt bursts) and shared-prefix trace with ≥75% common tokens, disjoint private suffixes; choose TTFT and ITL goodput thresholds from baseline and freeze prior to optimization. Record physical RAM, available headroom, MLX and OS counters, thermal/power profile. Use comparable batch/server path; if unavailable, label concurrent comparison not yet valid and resolve before M5.

**T-M0-04:** benchmark reproducible from manifest, structured results parse against schema (raw snapshot commit recorded), report median/tails with sample counts, baseline config digest and documented unavailable cases. No fabricated hardware data.

## M0.05 — Direct physical paging feasibility decision (B; after M0.02)

**Targets:** `spikes/paged_kv/`, `docs/adr/0003-physical-kv.md`.

Create a toy arena with 8 physical pages, page span 16, two logical sequences [2,5,1] and [2,5,7], shared prefix and disjoint tail. Prove a write of new token into selected physical slot, then read noncontiguous history with a custom kernel (first simple gather for correctness test only; then dot-product attention reads physical pages directly). Compare against dense reference. Validate prior arrays are immutable under MLX lazy semantics, storage ownership and aliasing; test whether output arena is copied in full, whether device-pointer interop is supported, whether barriers/order are sufficient between MLX and Metal, and whether actual GPU completion precedes reclamation. Capture allocation and trace evidence. A public custom primitive API does not establish safe mutable arena semantics. No private pointer extraction, undocumented ownership or CPU bounce as stable architecture.

Decision A: documented MLX extension with safe persistent storage and bounded writes. B: backend-owned Metal arena only if documented/validated synchronization and bridge path. C: dense-only release; retain logical page design but do not advertise physical paging. If spike cannot establish safety, mark M4 hardware implementation BLOCKED and timebox later research; continue mandatory chain. Preserve spike source and trace.

**T-M0-05 (conditional):** noncontiguous read parity, no arena-sized per-token copy, no host readback, repeat recycling under fences. Failure is acceptable for M0 if decision C recorded, not a feature pass.

## M0.06 — Contract lock and backlog (A/B/C; after M0.01–05)

Write ADRs for ownership/cursors, capability negotiation, memory reservations, MLX completion and dense/paged split, benchmark protocol. Create `include/edgellm/backend/abi.h` skeleton (typed descriptors from architecture §14), `Result<T>` C++20 design, build dependency boundary and initial mock event protocol. Freeze names/status enum values for first internal ABI; mark ABI unstable until M6. Create milestone gate manifest and issue dependencies.

### Gate M0

Mandatory: reproducible build and native MLX smoke on actual Mac, model/oracle lock, benchmark profile and evidence, ownership/ABI ADR. Paging decision recorded regardless of outcome. If Mac hardware unavailable, M0 hardware gates remain NOT_RUN, development of portable code may proceed but no release qualification. Deliver `artifacts/M0/gate.json`, ADRs, source anchors, backlog and test fixtures.

Primary references: [MLX C++ install](https://ml-explore.github.io/mlx/build/html/install.html), [extensions](https://ml-explore.github.io/mlx/build/html/dev/extensions.html), [async API header](https://github.com/ml-explore/mlx/blob/main/mlx/transforms.h), [MLX-LM Qwen3](https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/models/qwen3.py), [cache](https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/models/cache.py), [Apple M5 MLX](https://machinelearning.apple.com/research/exploring-llms-mlx-m5).

---

# M1 — Native C++ single-request inference

**Weeks 2–4 | Required | Depends M0.01–04 | A loader/API, B model execution, C oracle**

Demonstrate offline text and token-ID generation from unchanged Qwen2.5-1.5B-Instruct and Qwen3-4B snapshots. Verify each model against its own MLX-LM reference and capacity limits.

## M1.01 — Types, status and model schema (A)

**Targets:** `include/edgellm/types.hpp`, `src/model/{spec,registry}.cpp`, `src/weights/manifest.cpp`.

Define fixed-width IDs, checked shape arithmetic, status categories and project `Result<T>` (C++20, not `std::expected`). ModelSpec fields: hidden/layer/head/KV-head sizes, explicit head_dim, FFN, norm eps, RoPE type/base, tie flags, vocab, context, attention bias and dtype, quant descriptor per tensor. Enforce head divisibility and supported variants; do not infer unknown rope scaling or attention type. Parse config with limits; distinguish Qwen2.5 and Qwen3 Q/K head norms and biases. Model factory resolves explicit model type. Validate complete tensor inventory, optional/tied tensors, shape consistency, dtype, packed word layout and scale/bias shapes. Detect overflow before multiplication. Use canonical manifest digest for cache identity.

**T-M1-01:** golden config parse; unknown architecture, quant format, duplicate tensor, shape overflow, unsupported RoPE and context invalidity all reject with field context. CPU and MLX consume identical ModelSpec.

## M1.02 — Safe checkpoint and weight loader (A/B; M1.01)

**Targets:** `src/weights/{safetensors,loader,weight_manifest}.cpp`, `backends/mlx/model/weights.cpp`.

Read safetensors length/header safely; cap header bytes; validate offsets monotonic/nonoverlap (or explicit alias), exact data bounds, shape product vs dtype bytes, shard index, canonical root path. Check hashes once per install or policy; fail on missing files, no pickle/remote code. Load validated shard tensors through supported MLX API or explicit copy with accounted memory; avoid duplicate full checkpoint residency. Preserve original packed affine weights and scale/bias; do not silently convert quantization or transpose full model. Allow tied embedding/lm-head alias only with proven same semantics. Plan load budget using measured M0 overhead, include staging, report actual residency. On failure unwind partial model by RAII and drain any materialization.

**T-M1-02:** malformed headers, truncated file, overlapping offsets, oversized dimensions, traversal, bad hash, unsupported quant shape; compare tiny unpacked values and quantized matmul; instrument peak during load; repeat load/unload 20 times without live-model leak. Golden checkpoint has complete mapping.

## M1.03 — Reference decoder and numerical oracle (C; M1.01)

**Targets:** `backends/cpu_ref/{tensor,ops,decoder}.cpp`, `tests/golden/`, `tools/oracle/compare.py`.

Implement float32 small dense tensor operations and independent attention reference using stable softmax, explicit GQA mapping, RoPE convention and causal offset; reference affine dequant scalar path. Include embedding, RMSNorm, Q/K norm when required, attention, residual, SwiGLU and final logits. Cap dimensions; reference is correctness only. Implement tensor comparison with max absolute/relative, RMS error and top-k agreement; numeric tolerances frozen by fixture/dtype in M0, do not widen after regression without explanation. Use top-1 margin diagnostics for near ties. Test mask rows with zero valid keys and explicit behavior (padding rows unused, no NaN output). Reference code must not reuse MLX implementation as its oracle.

**T-M1-03:** tiny model prefill and decode logits against offline MLX-LM export; independent analytic tests for GQA, RoPE offsets and softmax; report numeric error for each layer.

## M1.04 — Native MLX forward implementation (B; M1.01–02)

**Targets:** `backends/mlx/model/{qwen2,linear,attention,decoder}.cpp`, `backends/mlx/runtime/context.cpp`.

Implement operations using pinned MLX C++ calls verified in M0. Tensor shapes initially `[B,Q,H]` hidden, `[B,Hq,Q,D]` queries, `[B,Hkv,Q,D]` key/value. Q/K normalization and biases follow model recipe exactly. RoPE applied to Q/K only, at absolute position; grouped heads use correct head mapping. Use native fast RMSNorm/RoPE/SDPA and quantized linear; do not materialize entire dequantized matrices. Full forward returns only requested last-token logits and updated K/V roots. Use one device owner, avoid per-layer eval/host synchronization. Force explicit evaluation of both logits and cache state before commit; inspect intermediate lazy graph retention. No shape-based silent precision fallback; log actual backend paths.

**T-M1-04:** compare per-layer slices and logits on short/long prompts; split prefill at 1/17/128 tokens vs full; attention Q=1,K>1; unsupported shapes reject. Trace confirms no unnecessary host sync within layer loop. Real Qwen2.5 model greedy fixture passes.

## M1.05 — Dense cache and token cursor (B/A; M1.04)

**Targets:** `backends/mlx/cache/dense_cache.cpp`, `src/state/sequence_cursor.cpp`, `tests/integration/dense_cache.cpp`.

Implement per-session contiguous K/V storage with explicit committed length and reserved capacity; grow geometrically or bounded chunks (measure actual copies), max context from manifest/config. Reserve old+new allocation peak before growth, account slice/copy staging; avoid unbounded concat graph. Keep padded capacity outside mask. On append, backend receives old C and q tokens, constructs candidate state; evaluate roots; publish only after successful completion. When functional updates create replacement array keep old root until candidate completion; error invalidates/rebuilds if old state cannot be proven intact. Cursor rule: after prompt of p tokens, C=p, first sampled token emitted but not computed; next step input is sampled token at position p. Final EOS/output-limit does not perform gratuitous forward. Retain known token history independently of KV; invalid cache may recompute without re-emitting old output.

**T-M1-05:** one/two/multi-chunk equivalence, position and cursor at boundaries 0/1/15/16/17/127/128/129; cache growth and mask tests; injected failure retains old state or invalidates explicitly; no duplicate output; profile bytes copied per growth and peak.

## M1.06 — Tokenizer, sampling and CLI (A/C; M1.01, M1.05)

**Targets:** `src/tokenizer/`, `src/sampling/reference.cpp`, `apps/cli/main.cpp`.

Provide token-ID JSON input first, then exact supported tokenizer adapter validated against offline fixtures; unsupported tokenizer/template explicit error. Bounded input bytes and token counts. Stream UTF-8 incremental decode with pending bytes and token-spanning stop strings; document whether stop tokens included. Implement greedy tie-break by token ID, temperature/top-k/top-p stable reference with per-request seeded RNG; validate parameters and NaN/all-masked handling. Initially transfer only selected logits row for CPU sampling, no full prompt logits. For reproducible fixture use greedy and deterministic count mode. CLI loads one model, prints tokens/text, stats to separate stderr/JSON; cancellation and error exit statuses.

**T-M1-06** Require atomic cache/cursor publication, explicit KV dtype and candidate validation before the first real-model caller. Verify invalid steps preserve committed state, then exercise seeded sampling, EOS/stop and UTF-8 streaming on the installed CLI.

## M1.07 — Real Qwen2.5 integration and benchmark (B/C; M1.04–06)

Qualify real Qwen2.5 logits, cursor progression and streamed token IDs against the pinned oracle. Profile warm prefill/decode, cold startup and peak memory on the installed runtime. Preserve the Qwen3 synthetic test and real BF16 failure for M1.10.

**T-M1-07** Require real Qwen2.5 parity and report each batch-1 prefill/decode ratio against the ≥90% matched MLX-LM target. Include raw runs, sample counts and peak memory.

## M1.08 — Native MLX GPU trace (B/C, M1.04)

**T-M1-08.trace** records kernel attribution on the tiny packed projection fixture. Preserve its historical evidence separately from real-model qualification.

## M1.09 — Native Qwen2.5 text generation (A/B/C, M0.03, M1.02, M1.06–07)

Resolve the unmodified local snapshot against the pinned locks. Verify native NFC, BPE, added tokens, chat template and incremental UTF-8 rendering. Run the installed CLI through native MLX with the original 4-bit weights and FP16 KV.

**T-M1-09** requires exact prompt and generated IDs, output bytes and finish reason for text and token input. Test relocation without Python, altered resources, cancellation and load/KV bounds.

## M1.10 — Native Qwen3-4B inference and text generation (A/B/C, M0.03, M1.07, M1.09)

Reuse the verified interfaces with the Qwen3 template and BF16 profile. Preserve the explicit head dimension and pre-RoPE Q/K normalization. Reproduce and fix the divergent greedy decode with the original inputs and frozen tolerances.

**T-M1-10** requires independent real-checkpoint logits, KV, exact greedy and rendered output parity, both template variants, default thinking off, installed CLI and capacity evidence. A synthetic fixture alone cannot qualify this model.

### Gate M1

Require verified logits and cache semantics, safe weight loading, native installed text and token-ID generation, measured memory and no Python runtime. Require M1.09 for Qwen2.5 and M1.10 for Qwen3-4B. Preserve independent model decisions and hand measured performance misses to M5. Deliver model mappings, goldens, benchmark data and the native binary.

---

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

---

# M3 — Unified scheduling, dense batching and chunked prefill

**Required for serving profiles | Depends M2 | A scheduler, B batch lowering, C trace replay**

Goal: multiplex sessions with bounded latency and memory, using the same cursor model for prompt, decode and replay. Do not claim mixed/ragged execution unless backend implements it. Implement deterministic simple policy first; calibrate time model after correctness.

## M3.01 — Scheduler input/output and progress accounting (A)

**Targets:** `src/scheduler/{scheduler,request_view,policy}.cpp`, `src/execution/batch_ir.cpp`.

Request view contains C committed KV, H known history length, E emitted output count, phase and pending sample; demand H−C, q>0 unless terminal. History may include emitted token not yet computed. Replay after preemption computes known tokens without sampling or emission until last known input; if pending sample already emitted and replay processes it, next logits may sample new token only at the correct frontier. Store per-plan `emit_policy` (none/next-token/verify) and expected cursor interval. Select compatible model, state layout, mode, dtype, shape and backend profile. Stable tie-break by priority/age/arrival sequence/slot. Introduce max requests, max batched query tokens, chunk cap, predicted iteration duration and reserve memory. Build deterministic plan, reserve transactionally, never submit partial invalid batch. Keep scheduler pure with explicit resource snapshot and clock; no backend calls in policy ranking.

**T-M3-01:** example p=5, chunk=2 → commits 2,4,5 and emits first output once; decode commits sixth known token and emits next; preemption/replay no duplicate; max output/EOS; deterministic tie-break, token budget conservation and incompatible group rejection.

## M3.02 — Admission, fairness and memory pressure policy (A; M3.01)

**Targets:** `src/scheduler/{admission,fairness,preemption}.cpp`.

Decode-first reservation protects interactive work; limit total decode token budget and rotate eligible requests, use age/service credit and periodic prefill quota to avoid starvation. Admit prompt only if minimum feasible state+workspace and eventual context policy permit (distinguish current reservation from worst-case admission guarantees); enforce max queue and deadline. When predicted time exceeds target reduce prefill chunk, never split single decode token; report unavoidable target miss. If pressure prevents progress, select inactive prefix eviction (M4) then low-priority non-inflight preemptable session with replay history; avoid immediate re-admission thrash using hysteresis/credit. When no feasible request, wait for event rather than busy loop. Prefix score initially zero; extension point M4. Define fairness bound in controlled fixture where workload load/capacity feasible, no promise under overload.

**T-M3-02:** mixed long/short arrivals, starvation test, oversized request reject, deadline expiry, pressure with no candidate, preempt/resume order, low-priority aging, no infinite loop on full budget; trace explains admission and deferral reason.

## M3.03 — Dense compatible batched execution (B; M3.01)

**Targets:** `backends/mlx/model/batch_forward.cpp`, `backends/mlx/cache/batch_dense.cpp`, `src/execution/shape_policy.cpp`.

Start equal-length decode cohort to validate `[B,H,Q,D]` shape and per-row position. Next handle variable contexts with bounded padding/masks, explicit per-sequence lengths, mask invalid past/future/padded positions. Padded work and extra cache copies must be included in memory estimates and cost model; avoid repeatedly concatenating all histories if profiling shows cost (persistent dense batch slots/compatible buckets as candidate, capability restrict if needed). Do not compute logits for padding. Handle join/leave and remap stable request slots to temporary dense batch indices; return results with request generation and expected cursor. Different prefill chunks may be separate cohorts; mixed decode+prefill only after dedicated correctness path. Keep B=1 dense path available. Compare native MLX-LM batch cache implementation for masks and copy costs, not assume same internal API.

**T-M3-03:** B=1/2/4/8, equal and unequal histories, lengths near bucket boundary, reorder rows, join/leave, invalid padded rows; per-request logits and generation match individual execution within locked tolerance; memory estimate covers padding/staging; explicit fallback metrics. No out-of-bounds read from padded slot.

## M3.04 — Chunked prefill and selected logits (B/A; M3.01, M3.03)

**Targets:** `src/scheduler/chunk_policy.cpp`, `backends/mlx/model/prefill.cpp`.

Chunk candidates 128/256/512/1024 or smaller if budget limited. For chunk starting at C, absolute positions C…C+q−1; each query at j sees keys ≤C+j. Preserve past cache; only final prompt/replay frontier samples. No intermediate full-vocab host transfer. Interleave compatible decode and prefill iterations when mixed batching absent. Optimize chunk size based on ITL target and measured prefill cost; report time model uncertainty. Protect long prompt completion with quota even under steady decode load. If backend cannot do chunked prefill for specific model profile, reject feature configuration or explicit whole-prefill mode.

**T-M3-04:** full vs chunk prefill equivalence for q=1, uneven last chunk, multi-session and nonzero starting C; no intermediate token output; cancellation between chunks; peak workspace bounded by candidate, not full prompt; compare mixed trace with chunking disabled.

## M3.05 — Cost model and scheduler calibration (A/C; M3.03–04)

**Targets:** `src/scheduler/cost_model.cpp`, `tools/bench/calibrate.py`, `configs/cost_profiles/`.

Measure device/host iteration costs by mode, batch size, query tokens, context lengths, shape padding, dtype/layout and model identity. Start lookup table plus conservative interpolation; use context-dependent feature (sum query×attended length, weight read amortization, padding), separate prefill and decode; no extrapolation silently outside measured region. Estimate p90 or conservative margin for ITL target and update EWMA by profile after stable samples. Persist keyed to hardware/model/MLX revision; invalidate mismatched config. Record predicted vs actual critical time and residual; when unknown use conservative cap. Tune token/chunk budgets with fixed trace, not by changing SLO after results.

**T-M3-05:** held-out combinations, report median absolute percentage error and p90 underprediction; initial target ≤25% median relative error on nominated profile, otherwise conservative cap and document. Cost feedback deterministic for same trace. No claim of hard deadline guarantee.

## M3.06 — Trace-driven benchmark and local serving adapter (C/A; M3.01–05)

Replay open-loop arrivals, preserve the M0 comparisons, and lock absolute TTFT, ITL, load, attainment, rejection and recovery limits before tuning. Compare matched vLLM Metal on the same target Mac with the same scorer. For serving profiles, implement the loopback SSE, readiness and metrics contract in RFC §14.8. Verify bounded buffers, disconnect, slow reader, typed overload and client-visible drain.

**T-M3-06:** target P95 ITL improvement ≥20% on mixed trace vs own whole-prefill baseline, report TTFT tradeoff; batch-1 regression ≤5% vs M1 matched; all accepted requests terminal; fairness and no hidden OOM. Performance target is not fabricated if trace unsuitable—report miss and revise policy or gate.

### Gate M3

Required: unified cursor policy, compatible dynamic batching, chunked prefill with parity, deterministic replay, bounded memory and fairness in feasible controlled workload. Serving profiles require the qualified local adapter, absolute benchmark limits and overload behavior. Mixed/ragged support requires separate parity and performance evidence. Deliver cost profile, scheduler trace, performance A/B, policy configuration and M4 integration contract. Maintain dense fallback as independently tested stable path.

---

# M4 — Physical paged KV and radix prefix sharing

**Required for paged-stable | Depends M0.05 and M2/M3 | A cache, B Metal, C verification**

Goal: provide vLLM-like allocation and SGLang-like exact-prefix reuse, without full-history reconstruction on decode. If M0 did not validate safe native storage, implement and test logical allocator/trie with mock only, and timebox GPU research; stable release stays dense. Do not equate logical pages or dense snapshots with PagedAttention. Week 9 allocator/trie + page-write; week 10 direct kernel and model integration; week 11 sharing, profiling, gate.

## M4.01 — Page pool, generation and reference ownership (A; M2.04)

**Targets:** `src/state/{page_pool,page_lease,page_table}.cpp`, `tests/property/page_pool.cpp`.

Fixed logical span P, initially 16; physical backend layout maps each logical page to all layer state. Allocate pool once or bounded slabs, charge physical residency separately from occupancy. States Free→Reserved→Committed/Retiring→Free. Page metadata generation, valid token count, sequence refs, radix refs, in-flight lease count; all mutation single owner. Reject stale generation and wrong arena/model. Reserve needed pages and private tail extension before submit. A page shared by prefix or multiple sequence readers is immutable; partial tail is private, explicit COW if any snapshot shares it. Lease spans plan until actual fence; no reclaim on host cancellation. Retiring page cannot be reserved. Mark only processed prefix valid on successful commit. Handle generation overflow via retire slot/arena. Validate counts with checked increments; no device pointers in core.

**T-M4-01:** conservation over 100k randomized reserve/commit/fork/release/cancel operations; no writable shared page; ABA test; rollback with multiple allocations; pool exhaustion no partial leak; in-flight pages never recycled. Tiny pool makes bugs reproducible.

## M4.02 — Page-aligned radix index (A; M4.01)

**Targets:** `src/state/{radix_index,prefix_key,eviction}.cpp`.

Compressed tree edges exact tokens in units of full page span; namespace = model/weight digest, tokenizer/template semantics, RoPE/mask, layout/precision, backend arena identity and authorized isolation domain. Use hash only for lookup acceleration then exact token match. On insert, split edge at shared page boundary; retain each page once per owned tree reference and explicitly count active sequence refs. Lookup returns longest valid prefix at or below safe replay boundary and lease. For prompt length p and no logits cache use `floor((p−1)/P)*P` max aligned hit; replay from that position so final prompt token generates logits without writing shared page. For nonaligned hits replay partial page, private tail. Publication only after full page completed and verified; no tentative speculation. Evict cold unpinned leaves, remove dead parents; reclaim when all refs and fences clear; cache metadata cap. Protect active shared prefix from eviction semantics (may drop cache ref if no future benefit, not physical live state). LRU by deterministic tick; later size/cost-aware scoring. Prefix hit metric matched vs reused/replayed tokens separate.

**T-M4-02:** exact hit p=P, p=2P, p=2P+1, prefix divergence mid-page, shorter/longer query, split/merge, duplicate insert, forced hash collision, isolation/model/version mismatch, leaf eviction with active readers, metadata cap; independent reference string trie comparison; page refs consistent.

## M4.03 — Physical layout and GPU page-write (B; M0.05, M4.01)

**Targets:** `backends/mlx/cache/paged_arena.cpp`, `backends/mlx/kernels/page_write.metal`, `backends/mlx/runtime/interop.cpp`.

Implement chosen M0 path with documented MLX extension or native Metal arena and proven interoperability. Freeze layout ID, dtype, page span, per-layer offsets/strides, alignment, max pages and buffer size. Candidate separate layer K/V buffers `[page,kv_head,token,dim]`; choose measured coalescing. Allocate persistent device page table and slots buffers in bounded pool; metadata update per iteration O(batch/pages) accounted. Write Q-token K/V to reserved slots; use explicit validation of write ownership/limits before dispatch; no writes to shared full pages. If functional MLX primitive creates whole-arena copy each step, reject path or redesign; do not bypass ownership. Order write→attention read on validated command stream/dependencies, ensure GPU completion and lifetime across MLX/Metal. No host bounce. Support dense reference export only in test path.

**T-M4-03:** arbitrary page permutation, slot 0/P−1, partial tail, multiple layers/heads, guard regions, non-overlap, repeated recycling with fence; exact copy parity; trace shows no full-arena copy or host readback. Device errors invalidate affected arena explicitly.

## M4.04 — Direct paged decode attention (B; M4.03)

**Targets:** `backends/mlx/kernels/paged_decode.metal`, `backends/mlx/cache/paged_attention.cpp`, `tests/golden/paged_attention.cpp`.

Implement reference paged attention on CPU first; GPU workgroup maps request/query head, GQA mapping floor(hq/(Hq/Hkv)), iterate logical page table, load valid key/value tile, causal mask by absolute positions and context length. FP32 accumulation and stable online softmax: merge partial `(max,sum,weighted_sum)` with rescaling; all-masked tile skip and define unused padded query output. Use vector loads where alignment allows; no materialized full attention score/history. Initial Q=1 and supported dimensions, then split-KV for long context: partial accumulators and merge kernel, bounded scratch. Tune P=8/16/32/64, threadgroup size and split threshold by device profile. Handle partial last page, noncontiguous IDs and contexts around page boundary. Benchmark bytes read vs expected KV access and launch count; reading history is normal, copying history to dense temporary is not.

**T-M4-04:** compare dense independent reference and native SDPA for random Q/K/V, noncontiguous pages, GQA, large/small logits, lengths 1/15/16/17/127/128/129/2K/8K/16K admitted, multiple B and split count; no NaN on masked padding; stable numerical tolerance; profiler confirms page table addressing and bounded scratch.

## M4.05 — Paged prefill and full-model integration (B/A; M4.02–04)

**Targets:** `backends/mlx/model/paged_forward.cpp`, `src/execution/cache_binding.cpp`.

For Q>1, implement tiled paged prefill or a bounded dense-prefill bridge that explicitly accounts historical reconstruction and only occurs in prefill; never claim direct paged prefill if using bridge. For a cold prompt, native dense SDPA may compute chunk K/V then write new slots; for later chunks with historical pages, choose direct kernel or budgeted gather only if capability advertises it. If bridge cannot fit, reduce chunk or reject; avoid unbounded scratch. Measure route B cross-stream waits, traffic and peak scratch at model depth against dense before choosing the bridge or an in-stream primitive. Build model forward for layout ID with page writes per layer and direct attention decode. Update page table on reservation only; release after completion. No automatic dense↔paged migration; explicit replay transaction or verified conversion with peak estimate. Verify final logits and cache slices against M1/M3, cached and uncached. Integrate prefix-aware admission using saved estimated prefill time vs age and queue load; do not starve cold requests.

**T-M4-05:** real model full prefill/chunks + decode, shared prefix forks with divergent outputs; compare against uncached dense baseline; cancel during page-write/attention, failure before publish; no duplicate logits replay; budget/pressure and reclaim tests.

## M4.06 — Profile and feature gate (C/B/A; M4.01–05)

Run cold/warm prefix traces and isolated attention microbench, measure direct decode, metadata traffic, arena growth, scratch, unique shared pages, prefix lookup/eviction and TTFT. Expected page count for S equal-length sessions sharing k full pages = k + sum private ceil((length−kP)/P), plus explicit reserved tails; compare physical occupancy, not sum refs. Report dense snapshot separately if implemented. Target warm TTFT ≥30% lower than cold on frozen ≥75% prefix fixture; paged batch-1 decode ≥90% dense baseline at declared context sizes. Check memory benefit vs dense when sharing and fragmentation accounted. If direct safety/parity fails, disable feature entirely; if safe but performance gate fails, experimental opt-in only. Release can ship dense stable with explicit blocker.

### Gate M4

Feature stable only if direct physical addressing, no per-step O(context) reconstruction, correctness, isolation, lifetime and memory gates pass and target profiling qualifies. Evidence includes GPU traces, kernel source/test results, randomized allocator/trie seed logs, page-count report, A/B benchmark and decision ADR. Logical-only mock progress never counts as real GPU feature completion.

---

# M5 — Profile-directed runtime and kernel optimization

**Required qualification per profile | Depends M1/M2 for batch 1, M3 for serving, M4 for paged | A runtime, B kernels, C perf**

Goal: achieve useful single-user and multi-session performance on M5 within the configured memory envelope. Keep native MLX paths; optimize only measured bottlenecks. First produce a baseline waterfall; then apply one optimization at a time. M4 experiments do not change dense baseline acceptance.

## M5.01 — Critical-path measurement and optimization backlog (C/B; profile prerequisites)

**Targets:** `tools/bench/{profile,compare}.py`, `src/telemetry/step_metrics.cpp`, `artifacts/M5/bottlenecks.md`.

Instrument ingress, queue, plan, metadata preparation, reserve, backend submit, eval/sync, sampling, output and completion. Use macOS Instruments/Metal System Trace or supported GPU capture; correlate batch ID with device timeline. Collect CPU allocation counts, copy bytes, MLX active/cache/peak, process footprint, thermal state; separate observed GPU time from wall wait. Profile B=1 and B=4/8, short and long context, cold/warm cache, quantized formats. Classify dominant bottleneck (host idle gaps, weight bandwidth, attention bandwidth, cache copy, padding, GEMM, sampling, compile). Calculate approximate roofline from measured bandwidth/compute and known tensor sizes, not theoretical peak as achieved. Rank by critical-path share and implementation risk; select two or three high-impact changes. Freeze A/B experiment plan before changes.

**T-M5-01:** matched baseline reproduces within recorded variance; timeline accounts for visible critical path and identifies unknown gaps; summarized traces (raw snapshot commit recorded) and metric definitions attached. No generic claim of GPU neural accelerator usage without evidence.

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

Use the locked batch-1 and serving workloads for each candidate. Retain ≥1.00× matched MLX-LM batch-1 decode, <10% scheduler/metadata share on nominated workloads, and ≥1.15× matched shared-prefix goodput for the paged profile as comparative targets. Use the same client-event scorer for vLLM Metal on overlapping tuples. Require absolute latency, sustained load, rejection, recovery and memory limits independently. Record unavailable comparisons as NOT_RUN and keep raw paired runs with thermal and precision controls.

### Gate M5

Required: correctness and resource regressions absent, matched baseline evidence, each enabled optimization independently justified, full feature flags and rollback path. Performance targets are proposed; release owner must explicitly approve documented deviations rather than mark them passed. Experimental features default off. Deliver traces, benchmark results, capability/profile tables and bottleneck-to-optimization mapping.

---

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

---

# M7 — Release qualification and delivery

**Required per release profile | Depends on RFC §14.8 gates | A release, B target device, C validation**

Goal: ship a reproducible native runtime with an explicit support matrix, evidence and known limitations. Do not ship experimental paging as stable to satisfy schedule. Start soak as soon as candidate freezes; fix blockers and rerun affected gates.

## M7.01 — Freeze release candidate and capability matrix (A/B/C)

**Targets:** `VERSION`, `CHANGELOG.md`, `docs/support-matrix.md`, `configs/release/`, `artifacts/M7/gate_manifest.json`.

Freeze commits, dependency locks, model hashes, compiler/SDK and release profiles; make all optional flags explicit. Enumerate tested combinations of model family/revision, weight/KV format, context, batch, hardware/OS, dense/paged, tokenizer, speculation and server; unsupported combinations return typed error. Label `stable`, `experimental opt-in`, `unsupported` separately. Review previous gates and blockers; no mandatory NOT_RUN accepted. Validate the required gates for the selected profile. Freeze absolute service and footprint limits and record allowed comparative deviations without changing measured status. Confirm model licenses and redistribution boundaries.

**T-M7-01** requires a clean build from frozen inputs, agreement between the capability matrix and runtime probe, typed rejection of invalid configurations and evidence of the selected execution path. Freeze per-model M1 and M2.06 evidence in a versioned release catalog. Preserve historical M0 receipts. Reject missing Qwen2.5 evidence on stable Mac profiles and Qwen3 claims backed only by another model's results.

## M7.02 — Correctness, security and fault regression (C/A; M7.01)

Run unit/property/golden/integration/conformance and sanitizer suites from prior milestones; validate tiny CPU and real MLX parity across supported profiles, full/chunk/paged as applicable, cancellation and preemption. Test malformed checkpoints, path traversal, oversized tokens/config/metadata, invalid sampling, malicious local input, queue overflow, slow clients, plugin trust path and ABI rejection. Check default logs do not contain prompt/output text, token IDs or raw private prefix keys; debug opt-in only. For serving profiles verify loopback default, external auth/TLS deployment, disconnect and bounded streaming. Verify shutdown timeout returns safely, reload model does not retain stale pages or plans. Build SBOM/dependency and license inventory, review known critical issues at pinned revisions before release. No claim of security sandbox for native plugin.

**T-M7-02:** all mandatory tests pass, no unresolved critical correctness/security bug, sanitizer evidence on CPU/mock (not GPU sanitizer coverage), no unreviewed experimental defaults. Report unsupported cases explicitly.

## M7.03 — Real hardware stress, memory pressure and soak (B/C; M7.01)

**Targets:** `tools/bench/soak.py`, `configs/test_profiles/soak.json`, `artifacts/M7/soak.jsonl`.

24h on nominated M5 machine, use bounded churn with mixed short/long requests, join/leave, cancellation, deadlines, slow consumer, repeated model load/reload at controlled intervals and artificial internal memory cap pressure. Record sequence/event counts, peak and periodic process footprint, MLX active/cache/reserved and native Metal separate counters, pressure/swap, thermal, error/reject count and live handle/page counts. Establish post-warmup steady envelope before test; use identical quiescent snapshots after drain to distinguish retained allocator cache vs leak; require live handles/refs back to baseline and no monotonic unexplained growth. Do not induce OS-wide OOM intentionally. Real device lost only if safe controlled method; mock fault suite covers it otherwise. Inject process shutdown/restart and verify clean initialization, no stale state. If crash/deadlock/corruption, fix and rerun 24h on new candidate; no extrapolation from short smoke.

**T-M7-03:** 24h target soak zero crash/corruption/deadlock, all requests terminal or explicitly rejected, no stale page/event use, budget admission honors hard ledger, measured footprint stays within declared policy or triggers documented pressure action. Attach raw periodic data and quiescent comparison; no hardware run means NOT_RUN.

## M7.04 — Final benchmark and resource qualification (C/B; M7.01)

Run matched MLX-LM and same-host vLLM Metal comparisons where the profiles overlap. Keep M0 regression traces and apply the separate absolute SLO and offered-load sweep on the installed candidate. Report startup, p50/p95/p99 TTFT/ITL, goodput through drain, rejection, recovery, peak footprint, and versioned evidence. Cap simulations supplement physical RAM tier data.

**T-M7-04:** run data reproducible and schema valid (raw snapshot commit recorded), matched baseline and results with limitations, no unexplained regression vs candidate stable path. Report SLO definition and denominator. Independent reviewer reruns representative profile.

## M7.05 — Packaging, SDK integration and deployment docs (A/B, M2.06 and M7.02)

**Targets:** `cmake/Install.cmake`, `packaging/`, `examples/`, `README.md`, `docs/operations.md`.

Install library, headers, CMake config, CLI and optional server, MLX/Metal resources as required, license notices, dependency manifest, checksums; do not bundle unlicensed model weights. Test clean macOS ARM64 environment with no Python runtime and non-build working directory; verify dylib/metallib lookup and offline execution after model download. Linux ARM64 package/core-only build and CPU-ref demo. Require the plugin example only for the external SDK profile. Verify package bytes, startup, idle/ready/peak and post-unload footprint on the lowest supported physical RAM tier. Provide model acquisition/checksum instructions, sample budget config, capability probe command, CLI token input/text example, embedding example, profiler/benchmark commands, troubleshooting unsupported dtype/shape/pressure. Document config and compatibility, how to disable experimental features and rollback previous release.

**T-M7-05** requires clean installation, downstream consumers, package checksums, portable paths, Python-free execution and reproducible CLI goldens. Verify trusted plugin loading for the external SDK. Run documented commands on their applicable platforms. Run `T-M7-05.qwen25` for the dense Mac profile and its descendants, and `T-M7-05.qwen3` for Qwen3 releases. Require both for a combined claim. Repeat prompt and token-ID parity on a relocated, offline installation with external read-only snapshots.

## M7.06 — Release decision and follow-up (A/B/C; M7.01–05)

Review gate JSON by required/optional status, test evidence, performance deviations, known issues, support matrix and risk. Release decision: PASS required gates + approved documented performance exceptions; HOLD on any correctness, ownership, memory safety, ABI mandatory, hardware soak or reproducibility failure. Create tagged source release v0.1 only after approval; publish changelog, package checksums, artifacts index and benchmark report. Add M8 intake checklist for real vendor NPU (SDK/API, device memory/compute, quant support, static/dynamic graph, stream and DMA semantics, model import, conformance, performance); M9 CPU optimization, M10 hybrid/MoE state, M11 distributed edge remain future work. No estimate for unknown vendor SDK. Record all deferred optional features and reason.

### Gate M7

Require passing profile-specific gates, installed consumer, soak, approved support matrix, absolute latency and footprint limits, and reproducible evidence. Hold any profile with missing mandatory evidence. Report independent SDK and experimental capabilities only where qualified.
