# M5 · Runtime performance and qualification implementation plan

> **For agentic workers** Use `superpowers:subagent-driven-development` or `superpowers:executing-plans` for task-by-task implementation. Track each step with its checkbox.

**Goal** Qualify batch-1, concurrent dense and paged paths against their own workloads and retain individually justified optimizations.

**Architecture** Instrument the installed M2 batch-1 path first. Extend it to the M3 and M4 paths when available. Keep serial execution, native MLX kernels and CPU sampling available as controls. Each selected change gets an independent switch, correctness tests, measured benefit, footprint accounting and rollback.

**Tech stack** C++20, CMake/CTest, pinned MLX C++, optional Metal kernels, offline Python benchmark analysis, native target profiling.

**Spec** [Plan index](README.md) · [Milestone outline](../high-level/M5-performance-runtime.md) · [Architecture §14](../../design/draft/02-detailed-architecture.md#14-rfc-02-implementation-contracts-normative-design) · [Roadmap](../../design/draft/03-implementation-roadmap.md)

## Global constraints

- M5.01 and M5.06 run for each profile using its prerequisites. M2 supplies the embedded path, M3 supplies concurrent dense and M4 supplies the separately measured paged path. For a candidate deferred by the M5.01 measurements, verify its switch is off and the control path still passes, then record the omission and reason. Apply the candidate-specific implementation and A/B steps to the selected experiments.
- Preserve single-owner request/cursor mutation, `RequestKey{slot,generation}`, plan epoch, owned immutable `BatchIR`, C++20 `Result<T>` and `EmitPolicy::{none,next_token,greedy_verify}`. No speculative output or silent sampling, dtype, layout or context change. Core remains free of MLX headers and Python dependencies.
- Reserve unique allocations and overlap peaks through `MemoryEstimate`. Use actual completion to release buffers. Record allocator counters, process footprint, pressure and swap separately. Do not infer device time from a host wait or GPU kernel choice from hardware branding.
- Consume M0 `configs/bench/interactive.json`, `configs/bench/mixed.json`, `configs/bench/prefix.json`, `configs/bench/pressure.json` and `tools/bench/schema.json`. Match checkpoint, affine bits/group/scale, KV dtype, token IDs, generated count/EOS policy, seed/sampler, arrival trace and cache availability. Lock the MLX-LM revision and actual comparable API from M0.
- For each run configure/build, e.g. `cmake --preset macos-arm64-release` and `cmake --build --preset macos-arm64-release`. Rebuild after edits before CTest. Register the proposed tests in `tests/CMakeLists.txt`. Binaries go to `build/<preset>`. Use native `linux-arm64-debug` for portable correctness, `linux-arm64-asan` and `linux-arm64-tsan` separately for lifetime/race cases, and real macOS ARM64 release hardware for timings. Record unavailable hardware as `NOT_RUN`.

## Review focus

| Failure case | Owning regression |
|---|---|
| Nested host events overlap GPU work and inflate a claimed speedup | T-M5-01 verifies critical path and explicit unattributed gaps |
| A queued completion overwrites metadata for the next generation | T-M5-02 verifies immutable leased bytes on slot churn |
| Prepared work depends on an unresolved sampled input | T-M5-03 delays sampling and checks the submit log |
| Compile failure/eviction frees a plan still executing | T-M5-04 holds a lease and checks fallback and bounded recompiles |
| Dropping rejected requests or changing baseline cache policy inflates goodput | T-M5-06 rejects unmatched data and checks request counts and elapsed time |

## File map

| Package | Responsibility and primary targets |
|---|---|
| M5.01 | Timed events in `src/telemetry/step_metrics.cpp`, trace and comparison in `tools/bench/profile.py`, `tools/bench/compare.py` |
| M5.02 | Persistent metadata in `src/execution/batch_buffer.cpp`, `src/execution/slot_map.cpp`, `backends/mlx/runtime/batch_buffers.cpp` |
| M5.03 | Scheduling/ownership in `src/runtime/pipeline.cpp`, `src/execution/plan_epoch.cpp`, `backends/mlx/runtime/async_executor.cpp` |
| M5.04 | Device token selection in `backends/mlx/model/sampling.cpp` and bounded specialization in `backends/mlx/runtime/plan_cache.cpp` |
| M5.05 | Shape sweep in `tools/bench/microbench.cpp`, measured choices in `configs/kernel_profiles/selected.json`, with per-kernel targets in M5.05 |
| M5.06 | Calibrated policy in `configs/kernel_profiles/selected.json` and the M3 cost profile, with qualification in `tools/bench/compare.py`, `tools/bench/qualify.py` |

## Controls and experiment decisions

| Arm | Comparison to freeze before changing code |
|---|---|
| Persistent buffers | Same M3 scheduler, cache, model and mode. Change only buffer reuse and compare warm allocations, metadata time and incremental pool residency. |
| Pipeline | Start from the same buffer setting in both arms. Compare serial, one executing plus independent preparation, and separately qualified disjoint execution. |
| Device sampler | Hold compile and kernel selection fixed. Compare the same processor chain on selected logits rows, output IDs, readback bytes and critical-path wait. |
| Specialization | Hold sampler and shape arrivals fixed. Present cold compile and warmed execution separately, with the number of evictions and recompiles. |
| Kernel variants | Compare native dispatch to one variant at a time on locked shapes. Keep optional precision/quality tradeoffs in separate profiles. |

For each experiment use the same run pairs for the control and candidate. Freeze the estimator and uncertainty procedure before measuring candidates, e.g. a paired bootstrap of per-replay differences with a recorded seed and interval level. Compare the interval against the declared minimum benefit in the beneficial direction. Reject speed claims that rest on one run, a change in admission denominator, or different cache warmth. After individual decisions repeat the final stack against its full control to detect interactions.

### M5.01 — Critical-path measurement and optimization backlog

**Owners and prerequisites** C/B after M1.07 and the M2 installed engine for batch 1, M3.06 for serving, and M4.06 for stable paging. Use the M5.01 targets, `tests/unit/profile_comparison.py`, `tests/perf/critical_path.cpp`, `configs/bench/m5_experiments.json` and `artifacts/M5/bottlenecks.md`.

**Interface** Extend the M2 trace using `StepMetric{batch_id,epoch,key,stage,start_ns,end_ns,clock_domain,allocation_count,copy_bytes}`. Omit tokens/private cache keys. `profile.py` joins by batch/epoch and calibrated clock mapping, emits stage intervals, dependency edges and uncovered intervals. `compare.py` pairs by profile digest, run pair and scenario. Experiment records contain candidate, baseline flag, metric, minimum benefit, permitted regression/footprint limit, replication/uncertainty rule and rollback flag.

- [ ] Supply a synthetic 10 ms wall interval with 2 ms serial CPU, 5 ms device, 4 ms host wait nested in device and 3 ms uncovered. Assert 10 ms total, 3 ms unknown and 5 ms observed device. Without a device timestamp expect unavailable device duration.
- [ ] Run `ctest --preset macos-arm64-release --no-tests=error --output-on-failure -R '^T-M5-01'`. Expect the naive additive report to fail the non-overlap and unknown-gap assertions.
- [ ] Instrument ingress, queue, plan, reserve, metadata, submit, eval/sync, sample, output and observed completion. Correlate Metal System Trace or supported GPU capture with batch IDs. Count allocations, copy/readback bytes, MLX active/cache/peak, process footprint, thermal state and dropped events. Disclose dropped records and instrumentation overhead.
- [ ] Capture B=1,4,8 where admitted, short/long context, cold/warm, frozen affine formats. Estimate kernel time with max(FLOPs/measured FLOP/s, bytes/measured bandwidth) using rates observed for the same device and operation shapes. Document weight/KV bytes, padding/quant metadata and arithmetic intensity. Compare predicted bounds to timeline for idle, copy, padding, compute, sampling and compile costs.
- [ ] Repeat the red command with baseline/baseline paired captures. Record median/spread, unknown/unobserved spans and whether reruns reproduce baseline within its observed variation. Rank by time on the critical path, expected recoverable time and risk. Select two or three candidates, or document why fewer qualify. Before edits freeze candidate thresholds from these measurements with workload/precision/cap and acceptance rule in the experiment file.
- [ ] Future commit checkpoint — baseline instrumentation, `artifacts/M5/M5.01/` summary evidence (raw snapshot commit recorded), waterfall and predeclared experiment manifest.

### M5.02 — Persistent request and batch buffers

**Owners and prerequisites** A/B after M5.01. Use the M5.02 targets, `src/execution/batch_buffer.h`, `tests/unit/batch_buffer.cpp` and `tests/perf/batch_metadata.cpp`.

**Interface** `BatchBufferPool::acquire(const BatchIR&,uint64_t epoch) -> Result<BufferLease>` yields bounded writable preparation storage, sealed before submission. `SlotMap::resolve(RequestKey) -> Result<uint32_t>` verifies generation. `BufferLease` identifies the epoch, backing allocation, capacities and dirty byte intervals. Submitted leases release through the M2 completion adapter.

- [ ] Fill two slots, hold the first device event and cancel its request. While its bytes are leased, a new request must use distinct budgeted storage or receive a capacity error. After the fence and client mailbox drain, recycle the slot at a new generation and inject an old completion. Assert the submitted snapshots stay immutable and the stale key cannot change the new binding.
- [ ] Run `ctest --preset macos-arm64-debug --no-tests=error --output-on-failure -R '^T-M5-02'`. Expect a reuse-before-fence adapter to corrupt the first snapshot.
- [ ] If selected, pool bounded packed IDs, positions, lengths, offsets, selected rows and capability-specific physical tables. Use fixed capacity or bounded pmr, one allocation identity in the ledger per backing allocation, and a generation-checked stable slot map. Mark changed ranges only. Enforce byte/slot caps and full rollback on exhaustion. Preserve asynchronous batch ownership on fallback.
- [ ] Copy dirty metadata and selected output rows only. Inspect actual backend copies on the pinned API. Measure steady-state allocations, bytes transferred and scheduler/metadata time with `persistent_buffers` toggled. Include warm pool residency and peak during resize/fallback.
- [ ] Repeat the red command and `ctest --preset macos-arm64-release --no-tests=error --output-on-failure -R '^T-M5-02'`. Expect stable leased inputs, identical emitted sequences and ledger within cap. Enable only if the frozen bottleneck metric improves beyond variance inside the footprint limit. Archive both settings in `artifacts/M5/M5.02/`.
- [ ] Future commit checkpoint — lease-safe reusable buffers, or measured deferral with serial baseline intact.

### M5.03 — Asynchronous execution and bounded overlap

**Owners and prerequisites** A/B after M2.03 and M5.02's ownership decision. Use the M5.03 targets, `tests/fault/pipeline.cpp` and `tests/perf/pipeline_overlap.cpp`.

**Interface** `Pipeline::try_prepare(BatchIR) -> Result<PreparedPlan>` takes owned inputs and holds reservation plus leases. `try_submit(PreparedPlan&&) -> Result<ExecutionEvent>` validates dependencies and capacity before transfer. `on_completion(ExecutionEvent,ExecutionResult) -> Result<void>` routes actual completion by key/epoch, validates cursors and retires exactly once. A proven rejection returns ownership or aborts atomically. Ambiguous submission quarantines resources. The logical owner routes validated results through M2 `apply_completion(Plan&, ExecutionResult)`.

- [ ] With a mock virtual clock, delay sample A while request B arrives. Assert no plan submits A's next token until ready. Reorder disjoint completions, cancel while prepared and while submitted, fill queues, duplicate an old completion and lose the device during shutdown.
- [ ] Run `ctest --preset linux-arm64-debug --no-tests=error --output-on-failure -R '^T-M5-03'`. Expect the naive queued-equals-complete adapter to release the running lease early.
- [ ] First process ingress/cancellation/independent admission while one backend worker materializes all cache and selected logits roots and synchronizes. Wake via event/CV. A second independent or input-independent skeleton may be prepared with its own metadata, leases and reserved peak. Cap one running plus one prepared.
- [ ] Submit only resolved work. Two executing plans require proven backend capability, disjoint state, extra peak reservation and reordered-completion tests. Keep same-sequence execution serial unless an explicit device dependency capability proves all token/state dependencies. Never guess a sampled input. Drop never-submitted prepared leases on cancel. Retain submitted leases until fence, quarantine on unproven completion. Drain with bounded timeout.
- [ ] Repeat the red command and both sanitizer configurations. Use `ctest --preset macos-arm64-release --no-tests=error --output-on-failure -R '^T-M5-03'` to pair serial and `pipeline_overlap` modes. Expect exact outputs/events per request and measured overlap in correlated intervals, with memory within cap. Enable only for repeatable latency/goodput benefit. Keep the synchronized worker when only stream-level completion is available.
- [ ] Future commit checkpoint — validated overlap mode, cap and rollback with timelines in `artifacts/M5/M5.03/`.

### M5.04 — Device sampling and graph/shape specialization

**Owners and prerequisites** B after M5.01–02. Use the M5.04 targets, `tests/conformance/device_sampling.cpp` and `tests/unit/plan_cache.cpp`. Evaluate the two switches independently.

**Interface** `sample_device(const SelectedLogits&, const SamplingOptions&, RequestRng&) -> Result<TokenId>` follows M1 processor order/status. `PlanCache::acquire(const PlanKey&) -> Result<CompiledPlanLease>` keys by model/weights, backend/device revision, dtype/quantization, layout, shape bucket, execution/emit mode and sampler specialization. Fallback runs the equivalent native eager path.

- [ ] For tied maxima at IDs 2 and 7 assert 2. Test NaN/all-masked and parameter errors against the exact frozen M1 status/token. Reverse request order at fixed seeds. Fill a one-entry cache, hold its lease, change shape, inject compile failure and repeat the unsupported key.
- [ ] Run `ctest --preset macos-arm64-debug --no-tests=error --output-on-failure -R '^T-M5-04'`. Expect token mismatch on reversed ties or attempted eviction of a pinned entry with the unimplemented behavior.
- [ ] Implement negotiated greedy device argmax first, one token ID read per selected row. Measure actual wait and bytes alongside CPU row readback. Add optional temperature/top-k/top-p only after validating M1 processor order, independent RNG streams, fixed-seed scope and distribution tests under permutations.
- [ ] Probe pinned compile support for stable decode buckets. Reserve compile peak and resident bytes, cap count/bytes, evict only unleased entries. Warm admitted keys explicitly. Log unsupported dynamic shapes and bound retries for failed keys. Benchmark compile cost/cold latency separately. Preserve eager/drop-to-CPU semantics and precision.
- [ ] Repeat the red command and `ctest --preset macos-arm64-release --no-tests=error --output-on-failure -R '^T-M5-04'`. Expect matching M1 decisions and bounded recompile count under shape churn. Compare `device_sampling` and `shape_specialization` separately with matched output, footprint and frozen benefit criteria. Archive full conformance and paired samples in `artifacts/M5/M5.04/`.
- [ ] Future commit checkpoint — qualifying sampler/compile capabilities and independently tested fallbacks.

### M5.05 — Kernel optimization experiments

**Owners and prerequisites** B/C after M5.01. Use the M5.05 file-map targets, `tests/golden/kernel_variants.cpp` and `tests/perf/kernel_sweep.cpp`. If selected, use `backends/mlx/kernels/fused_rope_write.metal`, `backends/mlx/kernels/fused_residual_norm.metal` or `backends/mlx/kernels/quantized_kv.metal` for the corresponding experiment.

**Interface** `KernelCase{device,backend_revision,layout_id,weight_bits,group_size,dtype,M,K,N,context,mode}` maps to `KernelChoice{capability,variant,scratch_bytes,profile_digest}`. Missing keys use the validated native MLX path. Store per-case dispatch count, bytes, latency, numerical errors and end-to-end experiment ID.

- [ ] Reuse M0 affine weights and independent M1 dense FP32/dequant reference. Cover M=1,2,4,8,16,32,128,256 with actual model K/N, guard lanes, odd/tail shapes and unsupported GPU/SDK. Mutate group/scale interpretation to verify the numeric comparison fails.
- [ ] Run `ctest --preset macos-arm64-release --no-tests=error --output-on-failure -R '^T-M5-05'`. Expect the mismatched variant to fail the locked numeric tolerance before admitting a candidate.
- [ ] Sweep native quantized matvec/GEMM and identify actual kernels with capture, including TensorOps/MPP only where evidenced. For an M4-qualified path compare SDPA/direct paged, page size, split threshold, mask and dispatch overhead. Experiment with RoPE+page-write or residual/norm/activation fusion only for a measured critical-path cost. Bound scratch, guard vector tails and avoid full-weight dequantization buffers. Record accumulation precision.
- [ ] For optional 8/4-bit KV, define separate layout/capability, group size, scale/zero storage and padding before dispatch. Dequantize in attention. Compare gross bytes including metadata, peak, speed and predeclared fixed-corpus logit/quality limits against the original precision. Keep opt-in unless separately qualified. Label precision in every report.
- [ ] Repeat the red command across each admitted case. Pair the native path and each candidate via `kernel_profile` at identical precision for speed claims. Require repeatable end-to-end benefit, or an explicitly measured capacity/quality tradeoff for a precision experiment. Reject a lone microbench win. Store numerical results, captures and capability exceptions in `artifacts/M5/M5.05/`.
- [ ] Future commit checkpoint — profile-backed dispatch selections with native fallback and measured tradeoffs.

### M5.06 — Policy calibration and matched qualification

**Owners and prerequisites** A/C after M5.02–05 decisions, including evidenced deferrals. Use the M5.06 file-map targets, `tests/unit/qualify.py` and `tests/perf/matched_qualification.cpp`. For serving use the M3 cost profile and the locked open-loop load sweep from M3.06. For embedded qualification run the profile against the installed M2 candidate at batch 1. Apply only the M5 experiments exercised by the profile.

**Interface** `qualify.py` consumes immutable M0 manifests/SLOs, M3 trace/cost schema, raw reference/candidate runs and M5 experiment decisions. Emit each gate as `{id,required_for,status,evidence[],reason?}` with metric, target and measured value in referenced reports. Cost entries key hardware/model/backend revision, context/query, dtype/layout, shape bucket, padding and mode. Unknown keys use conservative caps.

- [ ] Build a timed fixture spanning 10 seconds with one compliant completion, one TTFT miss, one per-request P95 ITL miss, one rejection and one cancellation. Expect goodput 0.1 req/s with all five arrivals accounted. Change cache warmth, model digest or output count on one arm to demand invalid comparison. Absent concurrent baseline yields `NOT_RUN`.
- [ ] Run `ctest --preset macos-arm64-release --no-tests=error --output-on-failure -R '^T-M5-06'`. Expect qualification to fail a fixture that silently shortens the trace denominator.
- [ ] Retune costs on the selected stable path, lock config/profile digest and independently repeat with every accepted switch off/on from its control plus the final combination. Record rollback to native serial dense and verify parity after disabling. Preserve dense and paged as separate series.
- [ ] Run randomized alternating paired controls where feasible, with warmup and ≥10 independent batch-1 runs and ≥5 concurrency replays. Cover frozen interactive/mixed/prefix/pressure cases, cold/warm, low/high concurrency. Compare batch-1 to matched MLX-LM and concurrency to equivalent MLX-LM batch/server with identical sharing opportunity. Record sample counts, thermal/power, peak footprint, structured CSV/JSONL summaries, uncertainty and missing cases; prune raw CSV/JSONL once summarized and record the raw snapshot commit. Aim for ≥1,000 requests before interpreting P99 TTFT. Label sparse tails.
- [ ] Compute TTFT from API arrival to first emitted token, ITL from successive emission timestamps and TPOT=(last−first)/(outputs−1) for ≥2 outputs. Use M0 nearest-rank per-request P95 ITL with TTFT on multi-token goodput profiles. Goodput counts completed requests meeting both frozen SLOs per full trace elapsed wall second. Report rejections, cancellations, accepted outputs, p50/p95/p99, prefill and steady decode separately.
- [ ] Repeat the red command with real measurements. Target batch-1 decode ≥1.00× the matched 4-bit reference for every stable profile. Apply the ≥1.15× matched shared-prefix goodput target to the paged profile. For both serving profiles run the frozen absolute latency, attainment, rejection and recovery gates, and publish a same-host vLLM Metal comparison with the common scorer for matched cells. Compute scheduler+metadata CPU share as summed nonoverlapping on-critical-path active scheduler/metadata intervals divided by summed measured iteration critical wall time on the nominated profile. Target <10%, disclose overlap/unknowns and tiny-batch results. Report target misses and causes at frozen thresholds.
- [ ] Future commit checkpoint — calibrated profile, qualification and rollback evidence in `artifacts/M5/M5.06/`.

## Exit, evidence and handoff

Collect `artifacts/M5/gate.json`, `artifacts/M5/bottlenecks.md`, config locks, hardware/toolchain identity, commands, seeds, capabilities, raw paired runs, traces and decisions per switch. Required correctness/resource regressions block qualification. Use `FAIL` for a measured miss, `NOT_RUN` for a missing mandatory measurement and justified `N/A` for inapplicable optional capabilities. A release-owner performance exception is a separate recorded decision preserving the original gate state.

Deliver the qualified dense profile and any separately qualified paged profile to M6/M7, with supported shapes, switches, lifetime/peak estimates and rollback commands or configuration values (all optimization flags disabled selects the baseline). Keep experimental paths opt-in. Carry missing comparisons and remaining bottlenecks into release review.
