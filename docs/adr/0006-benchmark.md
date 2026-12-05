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

- `dense-stable` compares batch-1 decode and concurrent goodput to the matched
  MLX-LM reference.
- `paged-stable` adds the M4 direct-paged comparison; `paged-experimental` may
  report parity without a throughput claim.
- `spec-experimental` reports greedy-only benefit; no stochastic equivalence
  claim.
- `vendor-ready` makes no performance claim beyond ABI conformance.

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
