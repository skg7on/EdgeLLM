# M3 · Scheduling, dense batching and chunked prefill implementation plan

> **For agentic workers** Use `superpowers:subagent-driven-development` or `superpowers:executing-plans` for task-by-task implementation. Track each step with its checkbox.

**Goal** Advance multiple sessions safely within token and memory limits while reducing interactive latency during long prompt arrivals.

**Architecture** A deterministic policy proposes an owned batch using immutable request/resource snapshots. The M2 engine reserves, submits and commits it. The dense backend maps stable request keys to temporary rows, masks each row's valid keys and returns one result per scheduled intent.

**Tech stack** Native C++20 core, M1 CPU/MLX decoders, M2 mock/fence/ledger, CMake/CTest, offline Python calibration, M0 benchmark locks.

**Spec** Weeks 7–8. Requires the M2 engine gate, M1 individual execution fixtures and M0 frozen trace/SLOs. Covers FR-03, FR-02 integration and NFR-03/05. [Plan index](README.md) · [Milestone outline](../high-level/M3-scheduler-batching.md) · [Architecture §14](../../design/draft/02-detailed-architecture.md#14-rfc-02-implementation-contracts-normative-design) · [Execution guide](../high-level/00-execution-guide.md)

## Global constraints

- `RequestId` stays unique across recycled slots. Carry `RequestKey{slot,generation}`, epoch and `Cursor{prompt_len,history_len,committed_kv,emitted}` independently of batch row. Retain history on preemption.
- Use `EmitPolicy::{none,next_token,greedy_verify}` from §14.1. M3 executes the first two. M6 owns greedy verification. M2 owns all reserve/prepare/submit/fence/commit or abort decisions. Limit execution to one command in flight.
- Reserve checked peak bytes, slots and all padding/copies. Respect negotiated mode, model, dtype, state layout, context and bucket. Keep B=1 dense and separate decode/prefill cohorts available. Mixed/ragged execution is conditional. The local adapter is required for the serving profiles.
- Preserve M1 token, RNG, EOS and stop semantics. Omit token IDs and raw prefix keys from default traces. Keep opaque request identity, generation and epoch for replay. Build the named preset on the matching native host before each CTest invocation, e.g. `cmake --preset macos-arm64-release`, then `cmake --build --preset macos-arm64-release`. Register actual device and performance cases in the applicable preset.

## Review focus

| Risk | Regression that must expose it |
|---|---|
| Replay samples a token emitted before preemption | T-M3-01 starts replay at C=0 with two emitted tokens and compares the entire stream |
| Decode saturation or low-memory oscillation starves admitted prompt work | T-M3-02 measures a bounded service gap on a feasible load and tests event-driven waits under pressure |
| A departed row exposes padded/stale KV to its replacement | T-M3-03 poisons padding, permutes rows and reuses the same slot at a new generation |
| The final short prefill chunk has a wrong offset or extra logits | T-M3-04 compares final logits and host transfer counts at a nonzero start |
| Unmeasured batch shapes and dropped requests make performance look better | T-M3-05 rejects out-of-domain forecasts and T-M3-06 reconciles arrivals, terminal states and per-replay goodput |

## File map

| Area | Responsibility |
|---|---|
| `src/scheduler/`, `src/execution/{batch_ir,shape_policy}.cpp` | Request views, budget/fairness, time forecast and compatible grouping |
| `backends/mlx/{model,cache}/` | Dense row bindings, causal masking, chunk output and staged KV |
| `configs/{cost_profiles,bench}/`, `tools/bench/` | Configuration locks, calibration and matched replay |
| `tests/{unit,property,integration,perf}/` | Deterministic policy, dense parity, latency and capacity evidence |

### M3.01 — Scheduler input/output and progress accounting

**Owner/dependencies** — A (runtime), after M2.01–05 and M1.05. Evidence in `artifacts/M3/M3.01/`.

**Files** — `src/scheduler/{scheduler,request_view,policy}.cpp`, `src/execution/batch_ir.cpp`, `tests/unit/scheduler_progress.cpp`, `tests/property/plan_determinism.cpp`, `tests/CMakeLists.txt`.

**Interfaces** — `plan(span<const RequestView>, ResourceSnapshot, TimePoint) -> Result<PlanDecision>`. A decision holds an owned `BatchIR`, a wait condition or an explained rejection. RequestView carries key, cursor, retained-history view, phase, pending sample, remaining output, model/profile and arrival/service metadata. Clock, forecast and availability come in as values.

- [ ] Register T-M3-01. Use a five-token prompt, cap two. Assert `(C,H,E)` progresses `(2,5,0),(4,5,0),(5,6,1),(6,7,2)` after successful steps with `none,none,next_token,next_token`. Reset C=0 and retain seven known inputs. Assert replay produces no output at C=2,4,6. At C=7 sample only the next new token, if due. Compare output IDs and RNG draws with uninterrupted generation.
- [ ] Red — `ctest --preset linux-arm64-debug --no-tests=error --output-on-failure -R '^T-M3-01'` must detect duplicated emission or an invalid replay interval with a naive frontier policy.
- [ ] Compute demand H−C with bounds checks. Set q>0 within remaining budget, record prior C and q in each `StepIntent`, and snapshot the query bytes/absolute positions into `BatchIR`. Stop on EOS, output quota or terminal state. Enforce the M1 empty-prompt/BOS recipe.
- [ ] Group by compatible identity, dtype, layout, mode, backend and supported shape. Order deterministically using policy priority/credit, age, arrival sequence and slot. Bound rows, active requests, sum(q), chunk size, predicted iteration cost and available resources. Test mismatched layouts and stable ordering under input permutation.
- [ ] Revalidate keys, cursor and availability on the M2 owner. Reserve for the whole candidate or discard/replan it. Inject a changed memory snapshot between planning and reserve. Assert zero partial submissions. Advance cursor and emission only from validated M2 completion.
- [ ] Green — `ctest --preset linux-arm64-debug --no-tests=error --output-on-failure -R '^T-M3-01'`. Expect identical plans from identical snapshots, no duplicate outputs and token conservation on all seeds.
- [ ] Commit request views, planner and cursor tests. Attach serialized synthetic decision sequences and policy configuration.

### M3.02 — Admission, fairness and memory pressure policy

**Owner/dependencies** — A, after M3.01. Evidence in `artifacts/M3/M3.02/`.

**Files** — `src/scheduler/{admission,fairness,preemption}.cpp`, `configs/test_profiles/fairness.json`, `tests/unit/scheduler_admission.cpp`, `tests/property/fair_service.cpp`, `tests/CMakeLists.txt`.

**Interfaces** — `admit(RequestView, Limits, ResourceSnapshot) -> AdmissionDecision` yields admit/defer/reject plus reason. A wait decision specifies the next deadline or a queue, completion or reclaim notification. Policy records service credit, last serviced turn, preemption epoch and resume watermark.

- [ ] Register T-M3-02. Synthetic fixture configures one prefill opportunity every four feasible dispatches, separate mode cohorts, one long prompt and two rotating decode sessions with finite service and ample budget. Assert prompt service gaps ≤4 dispatches while eligible, both decodes advance, and each admitted request terminates. Include low-priority aging and newcomers.
- [ ] Red — `ctest --preset linux-arm64-debug --no-tests=error --output-on-failure -R '^T-M3-02'` must show the service-gap failure under strict decode-first ranking.
- [ ] Check request count/byte caps, deadline, negotiated context and output policy. Reject permanently impossible minimum state+workspace even on an idle device. Defer transient shortages explicitly. Document that reserving this step's peak does not reserve every future growth step.
- [ ] Bound decode reservation and rotate eligible requests. Accumulate service credit and dedicate periodic service to prompt/replay backlog. When a forecast exceeds target reduce prefill q. One indivisible decode may proceed if it fits hard resources. Record unavoidable time-target misses.
- [ ] On pressure use M2 pressure controls. Request inactive-prefix eviction only when the M4 extension exists. Dense prefix benefit is zero. Choose non-inflight low-priority victims with retained history, reset valid C on physical release and retain E. Use separate stop/resume watermarks and credit so the same request cannot cycle on unchanged pressure.
- [ ] Test expired queued requests, oversize context, all victims in flight, no feasible candidates and preempt/resume order. Assert zero additional policy iterations before the next waking event when no work fits. Record admission, deferral and preemption reasons per key.
- [ ] Green — `ctest --preset linux-arm64-debug --no-tests=error --output-on-failure -R '^T-M3-02'`. Expect fixture fairness bound, bounded queues and progress after reclaim. Report overload outcomes separately.
- [ ] Commit policy and fixtures. Save virtual-time timeline, maximum service gap and pressure/wake reasons.

### M3.03 — Dense compatible batched execution

**Owner/dependencies** — B (backend), after M3.01, M1.04–05 and the M2 negotiated MLX profile. Evidence in `artifacts/M3/M3.03/`.

**Files** — `backends/mlx/model/batch_forward.cpp`, `backends/mlx/cache/batch_dense.cpp`, `src/execution/shape_policy.cpp`, `tests/integration/dense_batch_parity.cpp`, `tests/unit/dense_shape.cpp`, `tests/CMakeLists.txt`.

**Interfaces** — `lower_dense(const BatchIR&, const ModelCaps&) -> Result<DensePlan>` returns row→key/epoch/prior C, actual q/valid lengths, padded shape, selected logits indices and candidate root bindings. Shape data feeds the backend's typed `ellm_estimate` through `MemoryEstimate` before preparation.

- [ ] Register T-M3-03. At B=2 use prior lengths 3/7, q=1, then permute rows, retire one and join a new key (also test recycled slot). Poison padded/stale KV with different large finite sentinels. Assert row logits stay within locked M0 tolerances of each B=1 run and emitted greedy sequences match.
- [ ] Red — `ctest --preset macos-arm64-debug --no-tests=error --output-on-failure -R '^T-M3-03'` must expose a row identity, causal mask or unsupported batching failure before enabling the capability.
- [ ] Establish equal-length decode for B=1/2/4/8 using [B,H,Q,D] and row-specific absolute positions. Remap result rows back to key/epoch/expected cursor. Release old bindings only after the M2 fence.
- [ ] Implement bounded padding for variable contexts. For right-padded rows with compact valid keys, query j<q sees valid keys k≤C+j. Exclude all other keys. Skip invalid query rows and their logits/writes. If laying out history with internal padding, map physical indices to logical k first. Test lengths just below/at/above a bucket boundary.
- [ ] Include packed input/output staging, padded activation/mask, dense copy and overlapping KV roots in peak estimates. Compare instrumented bytes and work to estimates. Measure copy volume against the pinned MLX-LM batch-cache approach. Use narrower cohorts or reusable slots if copies dominate.
- [ ] Mark only supported shapes/modes eligible. Split incompatible rows into cohorts or dispatch B=1 with explicit fallback reason. Preserve request-local RNG, count padding and fallback. Reject impossible layouts before touching roots. Record row remapping and verify guard regions.
- [ ] Green — `ctest --preset macos-arm64-debug --no-tests=error --output-on-failure -R '^T-M3-03'` and `ctest --preset linux-arm64-debug --no-tests=error --output-on-failure -R '^T-M3-03'`. Expect actual MLX dense parity on Mac and portable shape/guard tests on Linux.
- [ ] Commit compatible dense lowering and negotiated shapes. Save individual-vs-batch logits, copy/peak bytes, padded work and fallback counts.

### M3.04 — Chunked prefill and selected logits

**Owner/dependencies** — B/A, after M3.01 and M3.03. Evidence in `artifacts/M3/M3.04/`.

**Files** — `src/scheduler/chunk_policy.cpp`, `backends/mlx/model/prefill.cpp`, `tests/integration/chunked_prefill.cpp`, `tests/unit/chunk_policy.cpp`, `tests/CMakeLists.txt`.

**Interfaces** — `select_chunk(RequestView, RemainingBudget, Forecast) -> Result<uint32_t>` bounds q by demand, tokens, available bytes, time and negotiated limits. The existing step intent identifies which row/last query needs logits.

- [ ] Register T-M3-04. For 257 known inputs run 128/128/1 versus whole-prompt B=1. Assert matching final roots/logits and emitted IDs, zero host logits transfers for the first two chunks, and one selected row at the frontier. Add q=1, multiple sessions and a replay with nonzero C.
- [ ] Red — `ctest --preset macos-arm64-debug --no-tests=error --output-on-failure -R '^T-M3-04'` must expose missing chunk support or an incorrect absolute offset on chunk two.
- [ ] Consider 128/256/512/1024 and smaller chunks for limited budget/remainder. Use the calibrated upper cost estimate when available, otherwise conservative caps. Preserve M3.02 periodic service and report uncertainty/target misses.
- [ ] Offset RoPE and causal mask by C. Preserve all committed past KV through candidate evaluation. On intermediate chunks compute only needed roots. On a sampling frontier project the final valid hidden row and return its result through M2.
- [ ] Alternate compatible prefill and decode cohorts when mixed mode is absent. Test cancel between chunks, cancel while a chunk is in flight, and invariant that discarded outputs do not change E. Check the measured temporary workspace against the chosen chunk estimate at the actual attended context.
- [ ] For unsupported profiles reject explicitly requested chunking or use explicitly selected whole-prefill mode. Keep a switch for the M3.06 matched comparison. Include a run with chunking disabled.
- [ ] Green — `ctest --preset macos-arm64-debug --no-tests=error --output-on-failure -R '^T-M3-04'`. Expect whole/chunk parity at locked tolerance, bounded temporary workspace, selected output counts and no extra emission.
- [ ] Commit chunking and selected-logit tests. Save transfer/peak counters, shape metadata and cancellation outcomes.

### M3.05 — Cost model and scheduler calibration

**Owner/dependencies** — A/C, after M3.03–04. Evidence in `artifacts/M3/M3.05/`.

**Files** — `src/scheduler/cost_model.cpp`, `tools/bench/calibrate.py`, `configs/cost_profiles/schema.json`, `tests/unit/cost_model.cpp`, `tests/perf/calibration.cpp`, `tests/CMakeLists.txt`.

**Interfaces** — `forecast(ProfileKey, BatchFeatures) -> Forecast{duration,upper_bound,coverage}`. Key hardware, backend/MLX revision, model/quant/KV dtype, layout, bucket and mode. Features include actual row lengths, B, q, sum(query × attended length) and padding. Profile stores measured range, robust center, high percentile and sample counts.

- [ ] Register T-M3-05. Feed synthetic corner measurements and a held-out interior point, then change model digest or exceed maximum observed context. Assert interior interpolation, unknown coverage with conservative cap for mismatches/extrapolation, and identical EWMA state for replay of identical samples.
- [ ] Red — `ctest --preset linux-arm64-debug --no-tests=error --output-on-failure -R '^T-M3-05'` must expose unsupported shapes receiving an unqualified forecast.
- [ ] Measure per-mode full iteration critical time from dispatch to usable result and record host submit, observed fence and device trace where available. Keep cold compile separate. Calibrate whole batches over nominated shapes. Include padding, context work and weight-read amortization.
- [ ] Interpolate only within supported measured neighboring cells. Use p90 duration or a conservative margin for scheduling, update keyed EWMA after stable samples. Persist schema/version and full lock digest. Invalidate stale profiles. For unknown shapes constrain work to the conservative cap and trace the choice.
- [ ] Split calibration combinations from held-out evaluation before fitting. For positive observed durations compute |pred−actual|/actual and signed underprediction (actual−pred)/actual. Report median absolute percentage error and p90 underprediction, units, coverage and sample count. Report zero/unusable observations separately.
- [ ] Green — `ctest --preset linux-arm64-debug --no-tests=error --output-on-failure -R '^T-M3-05'` checks fixture behavior. Run `ctest --preset macos-arm64-release --no-tests=error --output-on-failure -R '^T-M3-05'` on the nominated profile. Initial target ≤25% median relative error. On a miss record it, enable conservative caps and preserve the frozen SLO.
- [ ] Commit forecasting and profile schema. Save calibration/holdout manifests, raw residuals, derived profile and fallback decision.

### M3.06 — Trace-driven benchmark and local serving adapter

**Owner/dependencies** — C/A, after M3.01–05, with M0.04 trace locks and M1.07 baseline. Evidence in `artifacts/M3/M3.06/`.

**Files** — `tools/bench/replay_arrivals.cpp`, `tools/bench/report_scheduler.py`, `tests/integration/scheduler_replay.cpp`, `tests/perf/scheduler_ab.cpp`, `tests/CMakeLists.txt`. For `serve-stable`, add `apps/server/loopback.cpp` and `tests/integration/loopback_stream.cpp`. The daemon links the embedding library as a separate install target.

**Interfaces** — Replay reads the M0 trace/lock, policy configuration, token IDs and output count. Output per request includes scheduled/actual arrival, acceptance/deferral, first and subsequent emission times, consumption/disconnect, terminal reason and queue/prefill times. Iteration rows include selected mode, batch, padding, replay work, peak and forecast residual.

- [ ] Register T-M3-06. Replay a short trace twice on the virtual clock with a slow reader and a disconnect. Assert `arrivals == accepted + rejected`, `accepted == count_unique_terminal_ids()` after drain, surviving readers progress, and transition digests match. Include injected late arrivals, zero/one output and frozen boundary timestamps in the report fixture.
- [ ] Red — `ctest --preset linux-arm64-debug --no-tests=error --output-on-failure -R '^T-M3-06'` must catch a missing terminal or a report that excludes rejections without accounting for them.
- [ ] Drive scheduled arrivals independently of previous completions. Log actual API arrivals and consumption rates. Separate queue, prefill, host submit and observed completion. Include recomputed tokens, utilization, sampled lengths, fairness, pressure, dropped trace records and terminal reasons.
- [ ] Compare **own static/whole-prefill baseline vs own decode-first chunked** on the M0 mixed trace. Sweep B=1/2/4/8 where feasible. Also pair B=1 against M1 native execution. Use identical model revisions/quant, precision, inputs, sampling, output lengths, cache regime and hardware/power conditions. Warm up. Alternate A/B order, run ≥10 independent measured batch-1 trials and ≥5 concurrency replays per arm.
- [ ] Compute TTFT from actual API arrival. Compute ITL between consecutive emissions. Count successful requests satisfying frozen TTFT and nearest-rank per-request P95 ITL thresholds per wall second from replay start through final drain. Require full requested length on frozen multi-token profiles. Report cancelled/rejected/insufficient-ITL requests and sample counts. Calculate mixed-trace P95 across inter-token intervals within each replay. Report paired replay-level changes and spread, sample counts, TTFT tradeoff, separate cold/compile times and uncertainty. Aim ≥1000 requests for P99 TTFT.
- [ ] Register the serving case under T-M3-06. With the daemon enabled, require the RFC §14.8 routes, a pinned chat template and SSE field/finish/usage behavior. Assert 429 at a saturated ingress, 503 during drain, bounded bytes with a stalled reader, cancellation on disconnect, correct terminal accounting, bounded metric labels and privacy-safe output. Run the loopback suite before adding the adapter and retain the failing acceptance output.
- [ ] Implement the loopback adapter with the RFC §14.8 contract and the M2 engine API. Keep tokenizer/transport work bounded and keep all socket waits outside the owner. Rerun the loopback suite with Python absent from the installed serving environment. Document the supported request fields and error envelope.
- [ ] Freeze the M5/M7 production benchmark limits and load sweep under the [benchmark ADR](../../adr/0006-benchmark.md). Retain unchanged M0 controls. Score eligible offered requests across all dispositions, verify the overload recovery calculation with a fixed trace and archive raw client events. Run matched vLLM Metal on the overlapping pinned recipe on the same target Mac. Record unmatched cells with their exact differences. Reuse the scorer at M7.
- [ ] Green — `ctest --preset linux-arm64-debug --no-tests=error --output-on-failure -R '^T-M3-06'` verifies replay/accounting. Run `ctest --preset macos-arm64-release --no-tests=error --output-on-failure -R '^T-M3-06'` for measured A/B. Target mixed-trace P95 ITL improvement ≥20% vs own whole-prefill baseline and B=1 regression ≤5% vs matched M1. Record each miss or unavailable comparison explicitly. A harness mismatch requires an ADR and fresh baseline before tuning.
- [ ] Commit replay and reporting. Attach raw A/B records, policy/config digests, environment, reader outcomes and measurements against both baselines.

## Exit evidence and handoff

- Assemble `artifacts/M3/gate.json` with `id`, `required_for`, technical `status`, `evidence[]` and reason for missing/optional cases. Link each package's commands, timestamp, seeds, lock/commit and raw outputs. Keep target misses and hardware `NOT_RUN` visible beside any release decision.
- Require deterministic frontier/replay, parity for compatible dynamic batches and chunks, fairness under feasible controlled load, bounded reservations and terminal accounting. Report the actual capability matrix, including tested shape limits and narrow fallbacks.
- M4 inherits logical item ranges, dense parity oracle, reservation/lease hooks and the optional prefix-benefit hook. M5 receives the independent stable dense path, matched performance records, scheduler trace and cost/policy profiles. Dense qualification continues when physical paging is unavailable.
