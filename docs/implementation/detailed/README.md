# EdgeLLM v0.1 implementation plans

The next native CLI work is [M1.09 for Qwen2.5](M1-native-inference.md#m109--native-qwen25-text-generation) and [M1.10 for Qwen3-4B](M1-native-inference.md#m110--native-qwen3-4b-inference-and-text-generation). Run the [same acceptance commands](M1-native-inference.md#native-cli-acceptance) through the engine in M2.06 and the relocated package in M7.05. The [existing M1 rollup](../../../artifacts/M1/gate.json) predates these checks.

## Milestones

| Plan | Start when | Demonstration and decision |
|---|---|---|
| [M0 · Feasibility](M0-feasibility.md) | An ARM64 Mac, the reference artifacts and a build environment are identified | Run an installed C++ MLX smoke test, reproduce the oracle and freeze the benchmark. Choose an evidenced paging route or dense-only delivery. |
| [M1 · Native inference](M1-native-inference.md) | M0.01–04 supply a build, operation matrix, oracle and baseline | Qualify Qwen2.5 FP16 and Qwen3-4B BF16 text and token IDs independently on Apple MLX. Compare layers, KV, generated IDs and rendered bytes. |
| [M2 · Engine and memory](M2-engine-memory.md) | M0 contracts and M1 lifecycle semantics for M2.01–05. Model controls for M2.06 | Verify the installed CLI through the engine on Mac, retain submitted state through cancellation and drain, and run the embedding API on native ARM64 Linux. |
| [M3 · Scheduling and serving](M3-scheduler-batching.md) | M2 can reserve, submit and resolve a transaction | Replay mixed arrivals and qualify the bounded local streaming adapter. Freeze the absolute service limits and the same-Mac comparison. |
| [M4 · Paged KV and radix reuse](M4-paged-radix.md) | M2 state and M3 scheduling are available. Physical work also needs route A or B from M0.05 | Read discontiguous pages directly on the GPU and compare forks with dense inference. Qualify paging separately from the dense release. |
| [M5 · Runtime performance](M5-performance-runtime.md) | M1/M2 for batch 1, M3 for serving, M4 for paged serving | Profile each candidate on its own workload and reproduce the result with a matched A/B run and a rollback switch. |
| [M6 · Backend SDK](M6-backend-sdk.md) | M2 provides a typed preview contract. ABI freeze follows M8 device feedback | Build an independent preview plugin and test opaque state, drain and unload. External SDK and greedy speculation have separate qualification gates. |
| [M7 · Release qualification](M7-release-qualification.md) | Required predecessor gates have evidence for the candidate | Install from a clean prefix, reproduce the benchmark and complete the 24-hour target soak. Record the release decision against the exact candidate. |

Qualify `dense-stable` with M0 → M1 → M2 → batch-1 M5 → M7. Add M3 and concurrent M5/M7 for `serve-stable`. Add M4 and paged M5/M7 for `paged-stable`. M6 is an independent capability track. [Roadmap](../../design/draft/03-implementation-roadmap.md)

## What each performance gate compares

| Work package | Matched comparison on the nominated profiles | Target |
|---|---|---|
| M1.07 | Native batch-1 prefill and decode, each against the corresponding MLX-LM throughput | Each ≥90% |
| M3.05–06 | Forecast against held-out iteration time. Chunked scheduling against EdgeLLM whole-prefill on mixed arrivals. Batch 1 against the M1 native control | Median relative prediction error ≤25%, P95 ITL reduction ≥20%, batch-1 regression ≤5% |
| M4.06 | Warm versus cold TTFT on a ≥75%-reusable prompt. Direct paged decode versus dense decode at the declared contexts | TTFT reduction ≥30%, batch-1 decode ≥90% of dense |
| M5.06 / M7.04 | Batch-1 decode against matched MLX-LM. Shared-prefix goodput for the paged profile against equivalent MLX-LM batching. Same-host vLLM Metal for serving. Scheduler and metadata time on the iteration critical path | Relative targets of decode ≥1.00×, paged goodput ≥1.15×, CPU share <10%. Each stable profile also passes frozen absolute limits. |
| M7.04 / M7.05 | Installed runtime on each supported target tier | Required TTFT/ITL, serving load/attainment/rejection/recovery, package size, startup and footprint limits from ADR 0006 |

These are acceptance targets. Each comparison retains its own denominator, and a valid numerical result also requires the corresponding parity and memory checks.

## Starting a work package

1. Open the milestone and its linked outline. Each `Mx.yy` identifies work and its evidence. A is runtime, B is backend/device, and C is validation/performance. Read predecessor evidence before using a proposed interface or enabling an optional path.
2. Write the named failing assertion or fixture and run its command. A missing implementation or incorrect result should explain the failure. If the preset is already configured, rebuild after registering a test and after each code change. A filter that selects zero cases is an error. [CTest manual](https://cmake.org/cmake/help/latest/manual/ctest.1.html)
3. Implement the smallest testable change, rerun the package and its affected predecessor cases, then checkpoint the change with its evidence. The paths and type spellings are proposed implementation choices. When M0 validates an API or M2 changes an internal contract, update its dependent plans and ADR together. M6 freezes the public v1 ABI after M8 device feedback.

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

Keep summary evidence under `artifacts/Mx/Mx.yy/` (`gate.json`, `gate-inputs.json`, `README.md` and structured results) and the milestone roll-up in `artifacts/Mx/gate.json`. Raw logs, traces and inventories are pruned once summarized, with the raw snapshot commit and reproduction commands recorded. Each check carries `id`, `required_for`, `status`, `evidence[]` and an explanation for a failure, missing run or excluded capability. Key a result by acceptance case, target, backend and profile so a Linux fixture cannot satisfy a Mac device row. Record the source revision, locks, device/OS/SDK, commands, timestamps, seed, configuration and raw-file digests. A build or harness self-test can pass while a hardware row stays open. [Execution guide](../high-level/00-execution-guide.md)

| Status | Evidence required |
|---|---|
| `PASS` | The named test or measurement ran on the declared target and met its criterion. |
| `FAIL` | A run violated its assertion or threshold. Retain the summary evidence, impact and owner; record the raw snapshot commit for raw data. |
| `NOT_RUN` | Record the missing device, artifact, comparison or unfinished run. A required row holds qualification. |
| `N/A` | An optional capability was excluded from this profile. Record the reason and check its capability flag. |

**Benchmark convention.** Keep M0.04 reference-derived thresholds for regression. Freeze independent product limits before tuning and use TTFT and per-request nearest-rank P95 ITL to score eligible arrivals. Count goodput per wall second through final drain. Use at least 10 independent measured batch-1 runs after warmup and five concurrency replays. Aim for at least 1,000 requests for P99 TTFT and report sample count and spread. Separate cold load and first compilation from warm service. [Benchmark ADR](../../adr/0006-benchmark.md)

**Release decision.** Correctness, resource bounds, ownership, portability, reproducibility, absolute product limits and target soak require passing evidence. A comparative performance shortfall retains its measured result, including when an allowed exception is approved. `paged-stable` requires M4 device evidence. Safe paging pending performance qualification may be `paged-experimental`. Unproven safety leaves the feature unsupported. `spec-experimental` requires verified greedy rollback and measured benefit. `vendor-ready` applies to the independently qualified SDK. [Release qualification](M7-release-qualification.md)
