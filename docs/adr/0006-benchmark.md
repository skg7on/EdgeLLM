# ADR 0006: Benchmark and comparison protocol

- **Status:** Accepted
- **Date:** 2026-12-05
- **Work package:** M0.06
- **Owners:** Validation (C), Runtime (A), Backend (B)
- **Consumes:** ADR 0001, M0.03 locks, M0.04 workload/SLO locks
- **Supersedes:** none

## Context

M0.03 locked the model, tokenizer and numerical fixtures. M0.04 froze four
workload recipes, a shared token pool and per-cohort SLOs from matched MLX-LM
runs. M3/M5/M7 will compare a changing runtime against those locks. Without a
fixed comparison key and metric definition, a faster-looking result can come
from a different checkpoint, tokenizer, cache state, sampling policy or EOS
handling.

## Decision

### 1. Comparison key

Every performance record carries the same key:

- checkpoint revision and weight digest;
- quantization mode, bits and group size;
- tokenizer revision/template and special IDs;
- input token IDs and requested output length;
- KV dtype and cache initial state (empty, warm prefix, restored snapshot);
- sampling policy (greedy or seeded);
- device, OS, SDK, power/thermal state;
- workload digest, repetition count and warm/cold label.

A row that differs on any key field is not a comparison. It is a separate
observation.

### 2. Metrics

- `TTFT` = first emitted token timestamp minus admission API arrival. Report
  queue and prefill separately when available.
- `ITL` = interval between consecutive emitted tokens of one request.
  Per-request P95 uses nearest rank.
- `TPOT` = `(last - first) / (output_count - 1)` for at least two tokens.
- `Goodput` = requests satisfying the frozen TTFT SLO and the per-request ITL
  SLO, or TPOT when a TPOT SLO is frozen, per elapsed wall second, including the
  final drain.
- Report arrivals, completions, rejections and cancellations separately. Never
  change the denominator silently.
- For device timing distinguish submit, device execution when observable, and
  completion observed. Do not subtract asynchronous host intervals as if they
  were GPU time.

### 3. Sample counts and state

- Batch 1: at least 10 independent warmed runs after warmup.
- Concurrency: at least five trace replays with enough requests for a
  meaningful percentile; aim for at least 1,000 TTFT observations for P99.
- Report median plus spread and the sample count. Label cohorts with fewer than
  1,000 TTFT observations as descriptive.
- Report cold load and first compilation separately from warm service.
- Record thermal state and power mode; alternate A/B order when feasible.

### 4. Frozen locks and changes

M0.04 locks are the baseline:

- `configs/bench/locks/interactive.json` (4 cohorts),
- `configs/bench/locks/mixed.json` (2 cohorts),
- `configs/bench/locks/prefix.json` (4 cohorts),
- `configs/bench/locks/pressure.json` (2 cohorts),
- `configs/bench/locks/token-pool.json`.

Raw per-run journals and generated reports are not committed; the lock records
the workload digest, SLO digest, calibration receipt digests and sample count. A test
must be able to rebuild the workload from the checked-in recipe and token pool.

A baseline change requires an ADR and a rerun before tuning. After a baseline
change, every dependent comparison is invalid until repeated. A performance
claim with a missing rollback switch or a changed precision/cache/context
semantic is not a qualification.

### 5. Release use

- `dense-stable` compares batch-1 against matched MLX-LM.
- `serve-stable` adds absolute serving qualification and a same-host serving comparison.
- `paged-stable` adds M4 direct-paged and shared-prefix comparisons. Safe
  `paged-experimental` may report parity while stable performance qualification is pending.
- `spec-experimental` reports greedy-only benefit; no stochastic equivalence
  claim.
- `vendor-ready` makes no performance claim beyond ABI conformance.

## 2026-12-06 amendment · Product qualification

Preserve the M0.04 workload, receipt and SLO locks for regression comparisons. Their mixed TTFT ceilings are about 96–136 seconds and their prefix ceilings about 108–237 seconds. Retain those thresholds for the original replays. Define separate absolute interactive and serving limits in a versioned `configs/release/limits.json` before optimization. The release owner approves the limits and target tuples. A required unset limit or missing run holds qualification. Bind the limits digest to the eventual candidate manifest.

For each tuple, record model/checkpoint, weight/KV precision, tokenizer/template, hardware and physical RAM, OS, and app memory cap. Freeze prompt and output length classes, request deadlines, TTFT ceilings by prompt class and per-request P95 ITL ceilings on multi-token cohorts. For serving also freeze the load sweep, observation windows, rejection and overload recovery ceilings, and minimum sustained offered requests/s and SLO attainment over eligible arrivals. Count rejected, expired and failed eligible arrivals as misses. Run forced cancellation and slow-client cases on separate reliability traces with explicit disposition accounting. Measure recovery from removal of the overload until the first configured window at normal offered load meets the service limits again. Use integer nanoseconds and bytes, rates in requests per second and attainment/rejection fractions in [0, 1].

Record offered and actual arrivals, terminal dispositions, goodput through final drain, queue/prefill/stream times and tail sample counts. Report the highest **measured** sustainable rate on the frozen sweep that satisfies the attainment and rejection limits. Measure the installed runtime's package bytes without weights, cold and warm readiness, idle/ready/peak footprint, and post-unload footprint by a frozen deadline. M0 reports about 145 MB for the bundled MLX resources in a development prefix. Set the product package-size limit using actual release payloads and report dependency sizes separately. Store package, footprint, model, and harness receipts with raw results in the evidence store. [M0 packaging evidence](../../artifacts/M0/M0.01/README.md#deviations-and-limits)

Use pinned MLX-LM on the same Mac and identical recipe for strict parity and batch-1 throughput. Use pinned vLLM Metal for same-device serving on supported overlap and score both from raw client events with the same EdgeLLM TTFT and P95 ITL rule. Retain the matched MLX-LM concurrent reference wherever the workload can be reproduced. Record unsupported or non-equivalent cells and withhold ratios there. A llama.cpp comparison with a different quantization format reports its own quality and footprint. Freeze a new comparison before tuning if the workload, serving boundary or scoring changes.

## Consequences

- M3.06 replays the frozen traces and reports goodput with all terminal
  dispositions.
- M5.06 uses matched A/B runs and a rollback switch.
- M7.04 runs with exclusive device access and reports cold/warm separately.
- A performance shortfall remains recorded even if a release owner approves a
  documented exception.

## Evidence

- `configs/bench/locks/interactive.json`, `mixed.json`, `prefix.json`,
  `pressure.json`, `token-pool.json`
- `artifacts/M0/M0.03/tolerance_table.json`
- `artifacts/M0/M0.04/gate.json`
- `tests/perf/bench_contract.py`
- `tools/bench/run_reference.py`
