# M2.03 — Completion adapter, transactional state and fence-backed execution

Issue [#20](https://github.com/skg7on/EdgeLLM/issues/20). Evidence for the
[M2.03 closure plan](../../../docs/superpowers/plans/2026-12-20-m2-03-fence-backed-execution-closure.md)
and the [original implementation plan](../../../docs/superpowers/plans/2026-12-13-m2-03-fence-backed-execution.md).
The prior `f5fa104` package is preserved under
[`raw/f5fa104/`](raw/f5fa104/); this package records the closure revision.

## Status

**`PASS`** — all eight macOS `T-M2-03` cases pass on debug and release, the
full macOS debug suite passes 72/72, and the same seven portable cases pass on
all four Linux ARM64 presets (debug, release, ASan+UBSan, TSan). The four
presets were rebuilt and rerun in the Multipass aarch64 VM and by the
fixed-head GitHub Actions [Linux ARM64 CI run
51925729028](https://github.com/skg7on/EdgeLLM/actions/runs/51925729028) at
head `01f9f4e`.

- **Tested code revision (`revision`)** `01f9f4eb20453c619957d5c9759a60468132ab02`.
  This is the tree built and tested on both hosts.
- **Evidence revision (`evidence_revision`)**
  `1804e3ad8dc2426152cb53c4bc327dd2a044ffa7` — the commit whose tree adds the
  refreshed raw logs, traces and archived `f5fa104` raw files. A later
  metadata commit pins this value; the raw files did not change between the
  evidence and pin commits, so every `raw[]` digest matches
  `evidence_revision`.
- **Previous package revision** `f5fa104fd8a3bf5ef9c6920551478a2582e7f174`
  (evidence revision `65985e93455a9ea0675242f6fac35b6b6cf03ac0`), retained
  under [`raw/f5fa104/`](raw/f5fa104/) and linked from the dated work-package
  entries.
- **Closure fixes carried in `01f9f4e`**:
  - **Batch metadata lifetime.** The owned `ExecutionPlan` metadata is kept on
    the worker until a real child-first cleanup or retire acknowledgment; the
    unproven submit, failed poll, completion-error, device-loss and both
    readback device-loss exits leave it in place, and forced abandonment moves
    the owning vectors into process-lifetime storage. Owner-side pre-submit
    rejections (reservation refusal, failed claim, failed Prepared transition
    and failed advance posting) route through one `abort_staged` helper. A
    successful readback verifies the moved array addresses match those
    presented at prepare. Regression tests: `test_event_lost_after_write`,
    `check_destruction_without_proof`, `test_staged_budget_rejection`, plus the
    device-loss and post-accept exception cases.
  - **Unresolved reservation grant.** Quarantined commands keep the active
    `StepReservation` (resident bytes, held peak, margin and the capacity-one
    writer slot) in a move-only `QuarantinedStep` hold; a returned candidate
    or plan from a failed identity check is never closed early; forced
    abandonment moves the grant together with its budget and writer into
    process-lifetime storage; `EngineAccess::residency` counts the held
    estimate once and `budget_reserved_peak_bytes` observes the held peak.
    Regression tests: `test_quarantine_preserves_peak`,
    `test_quarantine_after_first_token`, `test_returned_candidate_without_event`,
    and the extended five-control reserved-peak checks in
    `run_inflight_control_through_poll_timeout`.
  - **Request outcomes and native identity.** The trace validator rejects
    empty and oversized inputs, duplicate terminals across a request's epochs,
    tokens after a terminal, duplicate tokens for one dense step, and joins
    each native command's fence, owner decision and retirement by request,
    epoch, nonzero submission/fence identity, KV range and positive equal
    expected/available K/V counts. Orphan retirements and commits after an
    aborted early client terminal are rejected. The parser is single-pass and
    the bound test exercises the kMaxRecords bound without large-file parser
    cost, keeping `T-M2-03.trace` inside the CI sanitizer timeout. Regression
    tests: `T-M2-03.trace` (`test_trace_request_outcomes`,
    `test_native_command_identity`, `test_trace_writer_bounds`) with red logs
    in `raw/red-trace.log` and `raw/red-real-trace-validations.log`.
  - **Native output counts.** `T-M2-03.mlx_fence` records
    `expected_outputs` and `available_outputs` for each measured parity step
    and requires exactly one captured physical command before inspecting the
    cancellation result.
- **Red assertions:** [raw/red-lifetime-engine.log](raw/red-lifetime-engine.log)
  and [raw/red-lifetime-quarantine.log](raw/red-lifetime-quarantine.log)
  preserve the metadata-release failures;
  [raw/red-grant-quarantine.log](raw/red-grant-quarantine.log) preserves the
  lost peak and early candidate/plan release failures;
  [raw/red-trace.log](raw/red-trace.log) preserves the old-validator failures;
  [raw/red-real-trace-validations.log](raw/red-real-trace-validations.log)
  records nine rejected mutations of the emitted traces.
- **Mac host:** Apple M5, macOS 27.2.1 (26B131), arm64, Apple clang 21.0.0,
  CMake 4.2.3, Ninja 1.13.2, MLX 0.30.5, Metal available. See
  [raw/environment.txt](raw/environment.txt).
- **Linux host:** Multipass VM `leading-tarantula`, Ubuntu 26.04 LTS, aarch64,
  GCC 15.2.0, CMake 4.2.3, Ninja 1.13.2, 4 cores. See
  [raw/linux-arm64-environment.txt](raw/linux-arm64-environment.txt).
- **CMake flags:** macOS presets use `EDGELLM_MLX=ON`, `EDGELLM_TESTS=ON`,
  `EDGELLM_BUNDLE_MLX=ON`; Linux presets use `EDGELLM_MLX=OFF`,
  `EDGELLM_TESTS=ON`.
- **Seed:** 2 (the mock's locked recipe seed).
- **Inputs and digests:** [gate-inputs.json](gate-inputs.json)
- **Gate:** [`gate.json`](gate.json) — decision `PASS` for the closure
  qualification; backend-owner review of `01f9f4e` is requested and not yet
  recorded.

## Acceptance rows

| Acceptance | Required evidence | Result |
|---|---|---|
| 1 · Transaction and controls | Proven pre-submit rejection restores prior state, grant and metadata ([red-lifetime](raw/red-lifetime-engine.log), [red-grant](raw/red-grant-quarantine.log), `test_staged_budget_rejection`, `test_cancel_before_transfer_blocks_submit`, `test_deadline_before_transfer_blocks_submit`, `test_shutdown_before_transfer_blocks_submit`); cancel, repeated cancel, deadline, detach and shutdown retain the lease across timeout (`run_inflight_control_through_poll_timeout`); stale generation, epoch, prior cursor, processed count and duplicate rows rejected (`test_wrong_epoch_payload_fails_closed`, `test_stale_generation_payload_fails_closed`, `test_duplicate_result_fails_closed`, `test_trace_request_outcomes`); no token/cursor/history/RNG change leaks (`test_reject_before_publication`). | `PASS` |
| 2 · Quarantine and terminal uniqueness | Fault CSV rows for lost metadata, held peak, second-step loss, unmatched returned event and failed/withheld teardown ([`transition-faults.csv`](transition-faults.csv)); before/pending/quarantined/reclaimed bytes, lease, release proof and terminal counts in `test_event_lost_after_write`, `test_quarantine_preserves_peak`, `test_quarantine_after_first_token`, `test_returned_candidate_without_event`, `check_destruction_without_proof`; zero premature reuse, duplicate terminals or fatal restarts; successful retry ends with zero transient handles; forced containment retains ownership ([red logs](raw/red-grant-quarantine.log), [raw/quarantine log](raw/macos-arm64-debug-m2.03.log)). | `PASS` |
| 3 · Native fence and parity | On the locked FP32 tiny-GQA fixture, full 8-token prefill, split 3/3/2 and decode compare against the CPU reference and oracle with `abs(actual-reference) <= 0.05 + 0.05*abs(reference)`, greedy IDs `173, 93`, both layers' K/V and each selected logits row materialized on the same stream ([`parity.json`](parity.json), [raw/mlx-fence.jsonl](raw/mlx-fence.jsonl), [raw/mlx-fence trace log](raw/macos-arm64-debug-mlx-fence.log)); six committed steps and one cancelled suppression each fenced and retired; missing-last-V and skipped-synchronization controls withhold the fence. | `PASS` |

## Test inventory

macOS `ctest -N -R '^T-M2-03[.]'` lists eight cases: seven portable and the
Apple-only `mlx_fence`. Linux lists exactly seven portable cases with no MLX
case ([raw/macos-arm64-debug-m2.03-inventory.log](raw/macos-arm64-debug-m2.03-inventory.log),
[raw/linux-arm64-debug-m2.03-inventory.log](raw/linux-arm64-debug-m2.03-inventory.log)).

| # | Case | Targets | Required |
|---|---|---|---|
| 1 | `T-M2-03.protocol` | portable | yes |
| 2 | `T-M2-03.plan` | portable | yes |
| 3 | `T-M2-03.submission` | portable | yes |
| 4 | `T-M2-03.commit` | portable | yes |
| 5 | `T-M2-03.engine` | portable | yes |
| 6 | `T-M2-03.quarantine` | portable | yes |
| 7 | `T-M2-03.trace` | portable | yes |
| 8 | `T-M2-03.mlx_fence` | apple-m5 only | yes on Apple |

## Commands and results

| Check | Command | Status | Evidence |
|---|---|---|---|
| Debug focused verbose | `ctest --preset macos-arm64-debug --no-tests=error --output-on-failure -V -R '^T-M2-03[.]'` | `PASS` 8/8 | [raw/macos-arm64-debug-m2.03.log](raw/macos-arm64-debug-m2.03.log) |
| Debug inventory | `ctest --preset macos-arm64-debug -N -R '^T-M2-03[.]'` | 8 cases | [raw/macos-arm64-debug-m2.03-inventory.log](raw/macos-arm64-debug-m2.03-inventory.log) |
| Debug full suite | `ctest --preset macos-arm64-debug --no-tests=error --output-on-failure` | `PASS` 72/72 | [raw/macos-arm64-debug-full-suite.log](raw/macos-arm64-debug-full-suite.log) |
| Release focused verbose | `ctest --preset macos-arm64-release --no-tests=error --output-on-failure -V -R '^T-M2-03[.]'` | `PASS` 8/8 | [raw/macos-arm64-release-m2.03.log](raw/macos-arm64-release-m2.03.log) |
| Release inventory | `ctest --preset macos-arm64-release -N -R '^T-M2-03[.]'` | 8 cases | [raw/macos-arm64-release-m2.03-inventory.log](raw/macos-arm64-release-m2.03-inventory.log) |
| Predecessor filter (macOS) | `ctest --preset macos-arm64-{debug,release} --no-tests=error --output-on-failure -V -R '^T-(M0-06[.]|M1-05[.]cursor|M1-06[.]sampler|M2-0[12][.])'` | `PASS` 18/18 each | [debug](raw/macos-arm64-debug-predecessor.log), [release](raw/macos-arm64-release-predecessor.log) |
| Core audits | `ctest --preset macos-arm64-debug -V -R '^T-M0-01[.]core_audit$\|^T-M2-02[.]core_audit$'` | `PASS` | [raw/core-audit-m0.log](raw/core-audit-m0.log), [raw/core-audit-m2.log](raw/core-audit-m2.log) |
| Native fence verbose | `ctest --preset macos-arm64-debug -V -R '^T-M2-03[.]mlx_fence$'` | `PASS` | [raw/macos-arm64-debug-mlx-fence.log](raw/macos-arm64-debug-mlx-fence.log) |
| Trace validator verbose | `ctest --preset macos-arm64-debug -V -R '^T-M2-03[.]trace$'` | `PASS` | [raw/macos-arm64-debug-trace.log](raw/macos-arm64-debug-trace.log) |
| Real-trace negative controls | nine mutated `mock.jsonl` / `mlx-fence.jsonl` copies rejected with reason | rejected | [raw/red-real-trace-validations.log](raw/red-real-trace-validations.log) |
| Engine trace | `build/macos-arm64-debug/edgellm_m2_engine_transaction --trace artifacts/M2/M2.03/raw/mock.jsonl` | 133 observations | [raw/mock.jsonl](raw/mock.jsonl), [driver](raw/mock-trace-driver.log), [validation](raw/mock-trace-validate.log) |
| Native trace + parity | `build/macos-arm64-debug/edgellm-m2-mlx-fence --trace artifacts/M2/M2.03/raw/mlx-fence.jsonl --parity artifacts/M2/M2.03/parity.json` | 28 observations | [raw/mlx-fence.jsonl](raw/mlx-fence.jsonl), [parity.json](parity.json), [driver](raw/mlx-trace-driver.log), [validation](raw/mlx-trace-validate.log) |
| Combined trace validation | `build/macos-arm64-debug/edgellm_m2_completion_protocol validate artifacts/M2/M2.03/raw/mock.jsonl artifacts/M2/M2.03/raw/mlx-fence.jsonl` | both accepted | [raw/trace-validate.log](raw/trace-validate.log) |
| Linux-prefixed mock trace | `build/linux-arm64-debug/edgellm_m2_engine_transaction --trace artifacts/M2/M2.03/raw/linux-arm64-mock.jsonl` + validate | 133 records accepted | [raw/linux-arm64-mock.jsonl](raw/linux-arm64-mock.jsonl), [driver](raw/linux-arm64-mock-trace-driver.log), [validation](raw/linux-arm64-trace-validate.log) |
| Fixed-head Linux ARM64 CI | GitHub Actions run [51925729028](https://github.com/skg7on/EdgeLLM/actions/runs/51925729028) at head `01f9f4e` | `PASS`: 7/7 M2.03 on all four presets | [debug](raw/linux-arm64-ci-debug-m2.03.log), [release](raw/linux-arm64-ci-release-m2.03.log), [asan](raw/linux-arm64-ci-asan-m2.03.log), [tsan](raw/linux-arm64-ci-tsan-m2.03.log), [CI environment](raw/linux-arm64-ci-environment.txt) |

## Linux ARM64 and CI

The four presets were reconfigured, built and run at `01f9f4e` in the native
aarch64 Multipass VM. Each requires exactly seven portable `T-M2-03` cases (no
MLX case) and 17/17 predecessor cases; no sanitizer diagnostics were reported.

| Preset | M2.03 | Predecessor | Evidence |
|---|---|---|---|
| `linux-arm64-debug` | `PASS` 7/7 | `PASS` 17/17 | [log](raw/linux-arm64-debug-m2.03.log), [inventory](raw/linux-arm64-debug-m2.03-inventory.log), [predecessor](raw/linux-arm64-debug-predecessor.log) |
| `linux-arm64-release` | `PASS` 7/7 | `PASS` 17/17 | [log](raw/linux-arm64-release-m2.03.log), [inventory](raw/linux-arm64-release-m2.03-inventory.log), [predecessor](raw/linux-arm64-release-predecessor.log) |
| `linux-arm64-asan` | `PASS` 7/7 (ASan+UBSan) | `PASS` 17/17 | [log](raw/linux-arm64-asan-m2.03.log), [inventory](raw/linux-arm64-asan-m2.03-inventory.log), [predecessor](raw/linux-arm64-asan-predecessor.log) |
| `linux-arm64-tsan` | `PASS` 7/7, zero warnings | `PASS` 17/17, zero warnings | [log](raw/linux-arm64-tsan-m2.03.log), [inventory](raw/linux-arm64-tsan-m2.03-inventory.log), [predecessor](raw/linux-arm64-tsan-predecessor.log) |

The fixed-head GitHub Actions [Linux ARM64 CI run
51925729028](https://github.com/skg7on/EdgeLLM/actions/runs/51925729028)
passed at head `01f9f4e` on all four presets with the exact seven-case M2.03
inventory; its logs, inventories and environment are under `raw/` with the
`linux-arm64-ci-` prefix. The Linux debug core audits also pass
([raw/linux-arm64-debug-audit.log](raw/linux-arm64-debug-audit.log)).

## Trace and validator

`--trace` on both drivers emits bounded, contiguous JSONL with provenance,
per-kind handle counts, submission/fence/decision/retirement order and root
counts. The engine traces have 133 observations (macOS and Linux) and the
native trace has 28 records covering direct destination tests and the real
engine path (seven engine owner decisions). Prompt contents, token IDs and
isolation keys are never written.

- **Validator checks:** rejects empty input and spans over `kMaxRecords`
  (65,536); counts every terminal once per request key `(instance, slot,
  generation)` even across epochs; rejects a token after a terminal and a
  second token for one dense step; keeps cursor continuity, generation,
  verifier root-count and overflow checks; joins native fence, owner decision
  and retirement rows by request, epoch, nonzero submission/fence identity, KV
  range and positive equal expected/available K/V counts; rejects orphan
  engine retirements and commits after an aborted early client terminal. A
  single-pass parser keeps bounded reads linear.
- **Parser bound:** [raw/red-trace.log](raw/red-trace.log) shows the old
  validator/reader accepting all of those mutations, and
  [raw/macos-arm64-debug-trace.log](raw/macos-arm64-debug-trace.log) records
  the fixed `T-M2-03.trace` pass.
- **Native output counts:**
  [`parity.json`](parity.json) records `expected_outputs` and
  `available_outputs` for every measured step (1/1 for frontier/decode/direct
  steps, 0/0 for intermediate split-prefill chunks).

## Native MLX parity

[`parity.json`](parity.json) records the refreshed decisions and errors:

- Full prefill + decode and split 3/3/2 prefill + decode publish every expected
  K and V root (`fence_proven: true`, `retired: true`) and match the
  double-precision CPU reference and locked oracle within
  `abs(actual-ref) <= 0.05 + 0.05*abs(ref)`; greedy IDs remain `[173, 93]` at
  positions 8 and 9. Maximum K/V error is `0.02656` and maximum selected
  logits error `0.03721`.
- Missing-last-V and skipped-synchronization controls withhold the fence with
  `available_v = 1` of 2 and zero synchronized roots respectively.
- Cancellation after enqueue records an early `client_terminal` row before the
  fence when the client observes the control terminal first, then
  `fence_proven: true`, `owner_suppressed` after the fence, `retired: true`, no
  token and zero early releases; exactly one captured physical command is
  inspected.

MLX allocator observations and process footprint remain `N/A` for M2.03
(M2.04/M5). No `.gputrace` is captured; the JSONL fence trace is recorded.

## Transition fault matrix

[`transition-faults.csv`](transition-faults.csv) has 66 rows: the original
Task 5 injections plus the PR #96 and re-review regressions and the closure
additions (`staged_budget_rejection`, `lost_event_metadata_retained`,
`held_peak_until_reclaim`, `second_step_device_loss`,
`unmatched_returned_event`, `failed_or_withheld_teardown`,
`forced_containment_retains_metadata`). Each row records expected/observed
phase, cursor delta, lease/charge timeline, terminal count and release proof.

## Deviations and notes

- **Reviewer:** Backend-owner review of closure revision `01f9f4e` is
  requested and not yet recorded. The previous re-review of `f5fa104` was
  recorded 2026-12-20 by `@skg7on`; its evidence and raw files are preserved
  under [`raw/f5fa104/`](raw/f5fa104/).
- **Historical results:** dated `6e47361` (2026-12-14) and `f5fa104`
  (2026-12-20) results remain in
  [docs/implementation/detailed/M2-engine-memory.md](../../../docs/implementation/detailed/M2-engine-memory.md),
  and their raw logs remain identifiable under [`raw/f5fa104/`](raw/f5fa104/).
- **Fault-matrix red/green controls:** red logs under `raw/` were produced by
  reverting only the relevant fix (metadata release in `device_worker.cpp`,
  `abort_staged` in `engine.cpp`, grant hold in `hold_quarantine`, and the old
  validator/reader) and rerunning the same tests; they were restored before
  the final green qualification at `01f9f4e`.
- **Linux environment:** the VM clock was synchronized to UTC before
  configure/build because its clock had drifted behind source timestamps.
- The MLX adapter cannot prove context destruction from a no-op drain, so a
  quarantined MLX engine stays contained and unreleasable under the Task 5
  policy until the process terminates. Allocator/process footprint evidence
  belongs to M2.04/M5; shared ledger work remains in M2.04, 100,000-operation
  replay in M2.05, and the installed engine/CLI path in M2.06.
