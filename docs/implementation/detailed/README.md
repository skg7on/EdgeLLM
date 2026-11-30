# EdgeLLM v0.1 implementation plans

Start with M0. Its first deliverable is a native executable that locates its Metal resources from an installed prefix. Its last deliverable is the set of locks, fixtures and ownership rules against which the other seven milestones can be tested. This workspace currently contains the design and milestone outlines. The code paths, commands and assertions below describe future work.

## Milestones

| Plan | Start when | Demonstration and decision |
|---|---|---|
| [M0 · Feasibility](M0-feasibility.md) | An ARM64 Mac, the reference artifacts and a build environment are identified | Run an installed C++ MLX smoke test, reproduce the oracle and freeze the benchmark. Choose an evidenced paging route or dense-only delivery. |
| [M1 · Native inference](M1-native-inference.md) | M0.01–04 supply a build, operation matrix, oracle and baseline | Generate from token IDs with the native Qwen2.5 decoder. Compare layer outputs, committed KV and batch-1 throughput against the locked reference. |
| [M2 · Engine and memory](M2-engine-memory.md) | M1 is numerically correct and the M0 contracts are available | Cancel a submitted request against a delayed fence, prove its state stays charged, then drain it. Run the same embedding API on native ARM64 Linux. |
| [M3 · Scheduling and batching](M3-scheduler-batching.md) | M2 can reserve, submit and resolve a transaction | Replay mixed arrivals. Show that differently sized requests keep their own cursors, that prefill receives service and that batching stays within the ledger. |
| [M4 · Paged KV and radix reuse](M4-paged-radix.md) | M2 state and M3 scheduling are available. Physical work also needs route A or B from M0.05 | Read discontiguous pages directly on the GPU and compare forks with dense inference. Qualify paging separately from the dense release. |
| [M5 · Runtime performance](M5-performance-runtime.md) | M3 dense batching is correct. Include M4 only for qualified paths | Profile one bottleneck, change one feature at a time, and reproduce the result with a matched A/B run and a rollback switch. |
| [M6 · Backend SDK](M6-backend-sdk.md) | M2 provides the typed backend contract and M5 supplies the stable baseline | Build a plugin as an independent SDK consumer, run its opaque-state graph through the engine, then drain and unload it. Greedy speculation has a separate gate. |
| [M7 · Release qualification](M7-release-qualification.md) | Required predecessor gates have evidence for the candidate | Install from a clean prefix, reproduce the benchmark and complete the 24-hour target soak. Record the release decision against the exact candidate. |

The dense sequence is **M0 → M1 → M2 → M3 → M5 → M6 → M7**. A dense-only decision in M0.05 leaves logical page tests available on mock and permits M5 dense qualification to proceed. M6 SDK design can use M2.02 while performance work continues. The release evaluation uses the qualified implementation. The roadmap's 16 weeks assume 2–3 experienced engineers and target hardware access. M8–M11 enter the follow-on backlog in M7.06. [Roadmap](../../design/draft/03-implementation-roadmap.md)

## What each performance gate compares

| Work package | Matched comparison on the nominated profiles | Target |
|---|---|---|
| M1.07 | Native batch-1 prefill and decode, each against the corresponding MLX-LM throughput | Each ≥90% |
| M3.05–06 | Forecast against held-out iteration time. Chunked scheduling against EdgeLLM whole-prefill on mixed arrivals. Batch 1 against the M1 native control | Median relative prediction error ≤25%, P95 ITL reduction ≥20%, batch-1 regression ≤5% |
| M4.06 | Warm versus cold TTFT on a ≥75%-reusable prompt. Direct paged decode versus dense decode at the declared contexts | TTFT reduction ≥30%, batch-1 decode ≥90% of dense |
| M5.06 / M7.04 | Batch-1 decode against matched MLX-LM. Concurrent goodput against the equivalent MLX-LM batch/server. Scheduler and metadata time on the iteration critical path | Decode ≥1.00×, goodput ≥1.15×, CPU share <10%. Report prefill separately |

These are acceptance targets. Each comparison retains its own denominator, and a valid numerical result also requires the corresponding parity and memory checks.

## Starting a work package

1. Open the milestone and its linked outline. Each `Mx.yy` retains the original scope and ownership. A is runtime, B is backend/device, and C is validation/performance. Read predecessor evidence before using a proposed interface or enabling an optional path.
2. Write the named failing assertion or fixture and run its command. A missing implementation or incorrect result should explain the failure. If the preset is already configured, rebuild after registering a test and after each code change. A filter that selects zero cases is an error. [CTest manual](https://cmake.org/cmake/help/latest/manual/ctest.1.html)
3. Implement the smallest testable change, rerun the package and its affected predecessor cases, then checkpoint the change with its evidence. The paths and type spellings are proposed implementation choices. When M0 validates an API or M2 changes an internal contract, update its dependent plans and ADR together. M6 freezes the public v1 ABI.

M0.01 creates the configure, build and test presets with matching names and binary directories under `build/<preset>`. The following is the intended local loop after M0.01. Use native Linux for portable suites and release presets for timed runs. Label suites by kind (`unit`, `property`, `conformance`, `golden`, `integration`, `mlx`, `perf`, `soak`). Register hardware measurements separately from fast report-validator tests and schedule the full soak explicitly. M2 exercises `linux-arm64-asan` (ASan + UBSan) separately from `linux-arm64-tsan` on CPU/mock.

```sh
cmake --preset macos-arm64-debug
cmake --build --preset macos-arm64-debug
ctest --preset macos-arm64-debug --no-tests=error --output-on-failure -R '^T-M1-05'
```

## Contracts carried between milestones

| Producer → consumer | Contract inspected at integration |
|---|---|
| M0 → M1/M3/M5/M7 | The dependency, model, tokenizer, fixture and workload digests identify every comparison. Keep raw prompted IDs in access-controlled benchmark fixtures and omit them from ordinary traces. |
| M1 → M2/M3/M6 | `Cursor{prompt_len, history_len, committed_kv, emitted}` distinguishes known history from materialized KV. Emitting the first token for a five-token prompt produces `(5,6,5,1)`. An interrupted replay may rebuild KV and must preserve previously emitted output. |
| M2 → M3/M4/M5/M6 | An owned `BatchIR` records request slot, generation, epoch, ranges and emission policy. The result carries the processed count and state disposition. Resolve it once on the engine owner after an actual fence. An unproven completion keeps its resources quarantined. |
| M2 → M4/M5/M7 | `MemoryEstimate` covers extra resident bytes, transient peak, required free slots and margin. Charge an arena once, reserve simultaneous old/new storage on growth, and retain charges through retirement. Compare process footprint, MLX allocator counters and native Metal measurements as distinct observations. |
| M3/M4 → M5/M6 | Device capabilities intersect with model, mode, shape and layout. Dense batching, direct paged decode, prefill via a bridge, snapshots and opaque state are separately negotiated. A feature that changes the cache representation needs an explicit new state or replay. |
| M0/M5 → M7 | The comparison key includes checkpoint, weight format/group, KV dtype, workload digest, token counts, cache state, sampling, device and power mode. Final batch-1 and concurrency targets each use their own matched reference. |

RFC §14 governs ownership, memory, execution and ABI whenever an earlier sketch differs. The consolidated draft contains the same execution guide and eight outlines as the split source files. The detailed plans add the test cases, task order, interfaces and decision evidence. [Concept](../../design/draft/01-architecture-concept.md) · [Architecture contracts](../../design/draft/02-detailed-architecture.md#14-rfc-02-implementation-contracts-normative-design) · [Requirements traceability](../../design/draft/02-detailed-architecture.md#15-requirements-to-milestone-traceability) · [Consolidated draft](../../design/draft/04-detailed-implementation-plan.md)

## Recording results

Put raw evidence under `artifacts/Mx/Mx.yy/` and the milestone roll-up in `artifacts/Mx/gate.json`. Each check carries `id`, `required_for`, `status`, `evidence[]` and an explanation for a failure, missing run or excluded capability. Key a result by acceptance case, target, backend and profile so a Linux fixture cannot satisfy a Mac device row. Record the source revision, locks, device/OS/SDK, commands, timestamps, seed, configuration and raw-file digests. A build or harness self-test can pass while a hardware row stays open. [Execution guide](../high-level/00-execution-guide.md)

| Status | Evidence required |
|---|---|
| `PASS` | The named test or measurement ran on the declared target and met its criterion. |
| `FAIL` | A run violated its assertion or threshold. Retain the raw data, impact and owner. |
| `NOT_RUN` | Record the missing device, artifact, comparison or unfinished run. A required row holds qualification. |
| `N/A` | An optional capability was excluded from this profile. Record the reason and check its capability flag. |

**Benchmark convention.** M0.04 proposes per-request P95 ITL (nearest rank) alongside TTFT for goodput. Freeze the two numerical SLOs from the baseline before tuning. Count completed requests satisfying both per wall second over the entire replay, including the final drain. Report arrivals, completions, rejections and cancellations. Use at least 10 independent measured batch-1 runs after warmup and five concurrency replays. Aim for at least 1,000 requests for P99 TTFT and report the sample count and spread. Separate cold load and first compilation from warm service.

**Release decision.** Correctness, bounds, ownership, ABI, native portability, reproducibility and the full hardware soak require passing evidence. A measured performance shortfall retains its recorded result even if the release owner approves a documented exception. `paged-stable` requires the M4 device gate. A safe implementation missing its performance gate can be `paged-experimental`. An unsafe or unproven implementation is `unsupported`. `spec-experimental` requires verified greedy rollback and measured benefit. `vendor-ready` describes the SDK conformance exercised in M6. [Release qualification](M7-release-qualification.md)
