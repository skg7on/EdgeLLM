# M2.03 — Completion adapter, transactional state and fence-backed execution

Issue [#20](https://github.com/skg7on/EdgeLLM/issues/20). Evidence for Task 7 of
the [M2.03 implementation plan](../../../docs/superpowers/plans/2026-12-13-m2-03-fence-backed-execution.md).
This package covers the PR #96 review and re-review fixes and refreshed local
qualification.

## Status

**`PASS`** — all eight macOS `T-M2-03` cases pass on debug and release, the
full macOS debug suite passes 72/72, and the same seven portable cases pass on
all four Linux ARM64 presets (debug, release, ASan+UBSan, TSan). The fixed-head
GitHub Actions [Linux ARM64 CI run
50036512946](https://github.com/skg7on/EdgeLLM/actions/runs/50036512946) passed
on all four presets at head `241228d` (source tree identical to tested
`f5fa104`), and the same presets were rerun in the native aarch64 Multipass VM
at the corrected revision. Backend-owner review of the corrected revision was
recorded on 2026-12-20; the previous CI run 49282785591 qualified `6e47361`.

- **Tested code revision (`revision`)** `f5fa104fd8a3bf5ef9c6920551478a2582e7f174`.
  This is the tree built and tested on both hosts. It contains the PR #96
  re-review fix wave.
- **Evidence revision (`evidence_revision`)** `65985e93455a9ea0675242f6fac35b6b6cf03ac0` — the
  commit whose tree adds the refreshed raw logs, traces, fixed-head CI logs and
  metadata. A later metadata commit pins this value; the raw files did not
  change between the evidence and pin commits, so every `raw[]` digest matches
  `evidence_revision`.
- **Review fixes carried in `f5fa104`** (each linked to its regression test in
  the review-closure table below):
  - Live cancellation, deadline and shutdown controls are rechecked under a
    shared `execution::ControlGate` at the worker's prepared-to-submit decision
    and again at the owner's final publication decision; the gate lock is held
    through the noexcept publication. Pre-submit controls prevent submission
    regardless of scheduling. Post-sampler controls suppress publication with
    unchanged KV/history/RNG and zero new tokens.
  - Device loss is quarantined through every status channel: failed poll, an OK
    poll carrying `ELLM_COMPLETION_ERROR` + `ELLM_STATUS_DEVICE_LOST`,
    completion OK carrying `DEVICE_LOST`, and `DEVICE_LOST` returned from either
    `read_result` or `read_selection` readback.
  - Physical cleanup is required before successful shutdown. Refused sequence
    closes of any failure status (including `IO_ERROR` and `INVALID_ARGUMENT`)
    retain ownership, strict handle proof and resident charges, retry
    child-first, block the next claim, and keep `shutdown(timeout)` returning
    timeout until cleanup succeeds. Failed prepare, pre-submit abort and
    no-result abort retain their candidate charges until cleanup is proven.
  - Forced engine destruction without teardown proof abandons the worker with
    its quarantined owners, pinned handles and backend session intact: no
    backend release runs without proof, for completion-time device loss,
    lost-event quarantines, or the built-in mock drain reporting
    `destroyed_out=0`.
  - Physical reserve is bound to the owner-approved estimate; any re-estimate
    drift or growth is rejected before reserve/submit with zero backend
    reservations and submissions.
  - Discarded mailbox-overflow candidate KV charges are retained until the
    physical close acknowledgement, preserving already visible tokens and one
    `slow_reader` terminal.
  - The worker polls a known pending event until a terminal fence or genuine
    loss, with a bounded polling interval rather than a fixed attempt limit;
    the five in-flight control cases inject real call-status `TIMEOUT` values.
  - The backend session is opened and finally released on the worker thread;
    open, execution and cleanup share one worker thread.
  - Legacy profiles lacking `ELLM_FEATURE_TRANSACTION` are rejected at
    negotiation with `unsupported_capability` before any reserve/estimate/submit.
  - Teardown proof is contingent on stopped work and reclamation of unreachable
    event/result children, verified independently against backend telemetry.
    A lost-event quarantine probe reaches zero live transient handles after
    retry, and destructor-time abortion leaves independent release counters
    unchanged.
  - MLX observations record fence proof, the owner's actual per-step commit or
    discard decision (including non-emitting steps, exactly once per step), and
    physical retirement separately. Request-level `client_terminal` rows stay
    distinct from the owner's decision, including when a cancellation terminal
    arrives before the worker fence.
  - The trace validator rejects an owner decision without its fence, duplicate
    decisions, missing decisions or retirement before decision by command
    identity, in addition to a published MLX decision without a fence and
    verified-teardown rows with live handles.
- **Original failing lease assertion / reproduction:**
  [raw/review-reproduction.log](raw/review-reproduction.log) records the
  original Task 1 assertions
  (`CHECK(leases_before_fence == 1 && emitted_delta == 0)`,
  `CHECK(leases_after_fence == 0 && releases == 1 && terminals == 1)`), their
  current line locations in `tests/fault/completion_protocol.cpp`
  (`T-M2-03.protocol`), the early-release negative control in
  `T-M2-03.trace`, an actual failing run of the premature-release regression at
  the pre-fix reviewed revision `b0687be`, and the fixed-revision probe outputs.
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
- **Gate:** [`gate.json`](gate.json) — decision `PASS` (local qualification and
  fixed-head CI run 50036512946 passed; backend-owner review of the corrected
  revision recorded 2026-12-20).

## Review closure

| Review item | Fix and regression test |
|---|---|
| 1. Serialize controls with submit/publication | `ControlGate` held at prepared-to-submit and through publication; `test_live_control_after_sampling_suppresses` (cancel + deadline, RNG/KV/history unchanged), `test_live_control_after_sampling_engine`, `test_cancel_before_transfer_blocks_submit`, `test_deadline_before_transfer_blocks_submit`, `test_shutdown_before_transfer_blocks_submit` |
| 2. Device loss through either status channel / readback | `execute_advance` maps failed poll, ERROR+`DEVICE_LOST`, completion OK+`DEVICE_LOST`, and result/selection readback `DEVICE_LOST` to quarantine; `test_completion_error_device_lost_quarantines`, `test_device_loss_quarantines`, `test_read_result_device_lost_quarantines`, `test_read_selection_device_lost_quarantines` |
| 3. Physical cleanup before shutdown / retained charges | Strict `close_requiring_proof` retains failed sequence closes (IO_ERROR, INVALID_ARGUMENT, RESOURCE_EXHAUSTED); child-first cleanup and owner block claims/reuse until close ack; failed prepare, abort and no-result abort retain candidate charges; shutdown times out until cleanup succeeds; `test_shutdown_sequence_close_refusal_retries`, `test_result_close_refusal_blocks_reuse_and_shutdown`, `test_sequence_close_refusal_status_retained`, `test_unresolved_retirement_blocks_next_claim`, `test_failed_prepare_retains_charge_until_cleanup`, `test_abort_cleanup_refusal_retains_charge`, `test_no_result_abort_retains_candidate_charge` |
| 4. Enforce approved memory grant | `AdvanceRequest::approved_estimate`; worker rejects drift/growth before reserve and reserves the approved record; `test_estimate_growth_rejected_before_reserve` |
| 5. Overflow KV charge through close ack | Overflow uses the same candidate-charge retention as other discarded candidates; `test_mailbox_overflow_retains_candidate_charge` |
| 6. Long pending polling | Bounded-interval loop until terminal fence/loss; `test_long_pending_without_cancel`, `test_long_pending_with_cancel` |
| Teardown telemetry / cleanup proof | Mock explicit teardown reclaims unreachable events/results; wrapper proof checks telemetry; final telemetry seam verifies transient counts zero; `finish_quarantine`, `test_destruction_after_quarantine_timeout` |
| Legacy profile negotiation | Worker rejects negotiated profiles without `ELLM_FEATURE_TRANSACTION`; `test_legacy_profile_rejected_at_negotiation` |
| Session on worker thread | Session open/final release on the `std::jthread`; `test_session_owned_by_worker_thread` |
| 7. No release without teardown proof | `DeviceWorker::abandon` parks pinned handles and the backend session for forced destruction when proof is absent; `test_destruction_after_quarantine_timeout` covers lost-event proof withheld, built-in mock drain `destroyed_out=0`, and completion-time `DEVICE_LOST`, with independent release counters unchanged |
| 10. MLX actual owner decision trace | `OwnerDecisionObserver` fires once per step at commit/discard; `FenceStage::fenced` vs `retired`; early `client_terminal` rows are distinct; validator enforces fence → decision → retirement by command identity; `test_cancellation_after_enqueue` (15 ms early terminal before fence), `test_trace_negative_controls`, `trace-validator-owner-red.log` |
| 12. Real poll timeouts / detach | In-flight controls inject two real `ELLM_STATUS_TIMEOUT` responses and check lease/charge after timeout before fence; detach accumulates consumed transition records; `run_inflight_control_through_poll_timeout` for all five controls |
| Trace validator controls | `published_without_fence_trace`, `verified_teardown_live_handles_trace`, missing/duplicate owner decisions and decision/retirement order by command identity rejected by `T-M2-03.trace` |
| Fault matrix completion | cancel, repeated cancel, deadline, detach and shutdown through poll timeout and matching fence; prepare failure; see `transition-faults.csv` |
| 13. Qualification refresh | Local macOS debug/release logs, full suite, parity, mock/MLX traces and all four Multipass Linux ARM64 presets regenerated at `f5fa104`; fixed-head CI run 50036512946 passed at head `241228d` on all four presets with the M2.03 logs and environment under `raw/linux-arm64-ci-*`; CSV path corrected to `transition-faults.csv`; pre-fix failing run recorded; backend-owner review of `f5fa104` recorded 2026-12-20 |

## Test inventory

macOS `ctest -N -R '^T-M2-03[.]'` lists eight cases: seven portable and the
Apple-only `mlx_fence`. Linux lists exactly seven portable cases with no MLX
case ([raw/macos-arm64-debug-inventory.log](raw/macos-arm64-debug-inventory.log),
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
| Debug focused verbose | `ctest --preset macos-arm64-debug --no-tests=error --output-on-failure -V -R '^T-M2-03[.]'` | `PASS` 8/8 | [raw/macos-arm64-debug-verbose.log](raw/macos-arm64-debug-verbose.log) |
| Debug inventory | `ctest --preset macos-arm64-debug -N -R '^T-M2-03[.]'` | 8 cases | [raw/macos-arm64-debug-inventory.log](raw/macos-arm64-debug-inventory.log) |
| Debug full suite | `ctest --preset macos-arm64-debug --no-tests=error --output-on-failure` | `PASS` 72/72 | [raw/macos-arm64-debug-full-suite.log](raw/macos-arm64-debug-full-suite.log) |
| Release focused verbose | `ctest --preset macos-arm64-release --no-tests=error --output-on-failure -V -R '^T-M2-03[.]'` | `PASS` 8/8 | [raw/macos-arm64-release-verbose.log](raw/macos-arm64-release-verbose.log) |
| Release inventory | `ctest --preset macos-arm64-release -N -R '^T-M2-03[.]'` | 8 cases | [raw/macos-arm64-release-inventory.log](raw/macos-arm64-release-inventory.log) |
| Native fence verbose | `ctest --preset macos-arm64-debug -V -R '^T-M2-03[.]mlx_fence$'` | `PASS` | [raw/macos-arm64-debug-mlx-fence.log](raw/macos-arm64-debug-mlx-fence.log) |
| Trace validator verbose | `ctest --preset macos-arm64-debug -V -R '^T-M2-03[.]trace$'` | `PASS` | [raw/macos-arm64-debug-trace.log](raw/macos-arm64-debug-trace.log) |
| Core audit | `ctest --preset macos-arm64-debug -V -R '^T-M0-01[.]core_audit$\|^T-M2-02[.]core_audit$'` | `PASS` | [raw/core-audit-m0.log](raw/core-audit-m0.log), [raw/core-audit-m2.log](raw/core-audit-m2.log) |
| Review reproduction | pre-fix failing regression at `b0687be`, fixed `completion_protocol` / `trace` / validate | fixed `PASS` exit 0 | [raw/review-reproduction.log](raw/review-reproduction.log) |
| Missing owner-decision negative control | remove all `owner_` rows from `mlx-fence.jsonl` and validate | rejected: `missing owner decision for fenced command` | [raw/trace-validator-owner-red.log](raw/trace-validator-owner-red.log) |
| Engine trace | `build/macos-arm64-debug/edgellm_m2_engine_transaction --trace artifacts/M2/M2.03/raw/mock.jsonl` | 128 observations | [raw/mock.jsonl](raw/mock.jsonl), [driver](raw/mock-trace-driver.log) |
| Native trace + parity | `build/macos-arm64-debug/edgellm-m2-mlx-fence --trace artifacts/M2/M2.03/raw/mlx-fence.jsonl --parity artifacts/M2/M2.03/parity.json` | 28 observations | [raw/mlx-fence.jsonl](raw/mlx-fence.jsonl), [parity.json](parity.json), [driver](raw/mlx-trace-driver.log) |
| Emitted macOS trace validation | `build/macos-arm64-debug/edgellm_m2_completion_protocol validate artifacts/M2/M2.03/raw/mock.jsonl artifacts/M2/M2.03/raw/mlx-fence.jsonl` | both accepted | [raw/trace-validate.log](raw/trace-validate.log) |
| Linux-prefixed mock trace | `build/linux-arm64-debug/edgellm_m2_engine_transaction --trace artifacts/M2/M2.03/raw/linux-arm64-mock.jsonl` + validate | 128 records accepted | [raw/linux-arm64-mock.jsonl](raw/linux-arm64-mock.jsonl), [driver](raw/linux-arm64-mock-trace-driver.log), [validation](raw/linux-arm64-trace-validate.log) |
| Fixed-head Linux ARM64 CI | GitHub Actions run [50036512946](https://github.com/skg7on/EdgeLLM/actions/runs/50036512946) at head `241228d` | `PASS`: 7/7 M2.03 on all four presets | [debug](raw/linux-arm64-ci-debug-m2.03.log), [release](raw/linux-arm64-ci-release-m2.03.log), [asan](raw/linux-arm64-ci-asan-m2.03.log), [tsan](raw/linux-arm64-ci-tsan-m2.03.log), [CI environment](raw/linux-arm64-ci-environment.txt) |

## Linux ARM64 and CI

The four presets were reconfigured, built and run on the tested revision in the
native aarch64 Multipass VM. Each requires exactly seven portable `T-M2-03`
cases (no MLX case) and 17/17 predecessor cases.

| Preset | M2.03 | Predecessor | Evidence |
|---|---|---|---|
| `linux-arm64-debug` | `PASS` 7/7 | `PASS` 17/17 | [log](raw/linux-arm64-debug-m2.03.log), [inventory](raw/linux-arm64-debug-m2.03-inventory.log), [predecessor](raw/linux-arm64-debug-predecessor.log) |
| `linux-arm64-release` | `PASS` 7/7 | `PASS` 17/17 | [log](raw/linux-arm64-release-m2.03.log), [inventory](raw/linux-arm64-release-m2.03-inventory.log), [predecessor](raw/linux-arm64-release-predecessor.log) |
| `linux-arm64-asan` | `PASS` 7/7 (ASan+UBSan) | `PASS` 17/17 | [log](raw/linux-arm64-asan-m2.03.log), [inventory](raw/linux-arm64-asan-m2.03-inventory.log), [predecessor](raw/linux-arm64-asan-predecessor.log) |
| `linux-arm64-tsan` | `PASS` 7/7, zero warnings | `PASS` 17/17, zero warnings | [log](raw/linux-arm64-tsan-m2.03.log), [inventory](raw/linux-arm64-tsan-m2.03-inventory.log), [predecessor](raw/linux-arm64-tsan-predecessor.log), [repeat](raw/linux-arm64-tsan-predecessor-repeat.log) |

The four presets above were rebuilt and rerun in the Multipass VM at tested
revision `f5fa104`, including the Linux debug `compile_commands.json` audit
([raw/linux-arm64-debug-audit.log](raw/linux-arm64-debug-audit.log)). The
fixed-head GitHub Actions [Linux ARM64 CI run
50036512946](https://github.com/skg7on/EdgeLLM/actions/runs/50036512946) also
passed at head `241228d` (source tree identical to `f5fa104`; only `artifacts/`
and `docs/` differ) on all four presets with the exact seven-case M2.03
inventory; its M2.03 logs, inventories and environment are stored under `raw/`
with the `linux-arm64-ci-` prefix. The previous fixed-head run 49282785591
qualified `6e47361`. CodeQL run 50036512708 also passed at head `241228d`.

## Trace and validator

`--trace` on both drivers emits bounded, contiguous JSONL with provenance,
per-kind handle counts, submission/fence/decision/retirement order and root
counts. The engine trace has 128 observations; the native trace has 28 records
covering direct destination tests and the real engine path. Prompt contents,
token IDs and isolation keys are never written.

- **Mock trace:** includes telemetry handle counts on quarantined and verified
  teardown rows, confirms zero transient handles after retry, and records the
  expanded fault matrix (post-sampler controls, estimate growth, overflow
  charge retention, close refusal retries, long pending, poll-timeout control
  matrix, legacy negotiation and destruction after timeout).
- **MLX trace:** records `fence_proven` (submit/fence order and independent
  root counts), exactly one `owner_committed`/`owner_suppressed` per produced
  step (observed on the owner thread at commit or discard, including
  non-emitting steps), and `retired` (physical release with
  `retirement_sequence`) as distinct rows. Client-visible terminals are
  `client_terminal` rows; the cancellation path records an early terminal
  before the fence and `owner_suppressed` after it.
- **Validator controls:** `T-M2-03.trace` rejects early release, duplicate
  terminal, lost quarantine charge, missing value root, dropped observation,
  **published MLX decision without a fence**, **verified-teardown rows with
  live handles**, **missing/duplicate owner decisions**, and **retirement or
  decision before its fence** by command identity; it accepts fenced abort,
  verified teardown, suppression and distinct early `client_terminal` rows.
  Removing every owner row from the emitted MLX trace is rejected by
  [raw/trace-validator-owner-red.log](raw/trace-validator-owner-red.log).
  [raw/trace-validator-red.log](raw/trace-validator-red.log) preserves the
  original Task 7 RED run of the incomplete checker; the fixed-revision GREEN
  control is [raw/trace-validator-green.log](raw/trace-validator-green.log).
  The produced-epoch regression still rejects an overflow token relabelled to
  the later step's epoch/KV range
  ([raw/trace-validator-epoch-red.log](raw/trace-validator-epoch-red.log)).

## Native MLX parity

[`parity.json`](parity.json) records the refreshed decisions and errors:

- Full prefill + decode and split 3/3/2 prefill + decode publish every expected
  K and V root (`fence_proven: true`, `retired: true`) and match the
  double-precision CPU reference and locked oracle within
  `abs(actual-ref) <= 0.05 + 0.05*abs(ref)`; greedy IDs remain `[173, 93]` at
  positions 8 and 9.
- Missing-last-V and skipped-synchronization controls withhold the fence with
  `available_v = 1` of 2 and zero synchronized roots respectively.
- Cancellation after enqueue records an early `client_terminal` row before the
  fence when the client observes the control terminal first, then
  `fence_proven: true`, `owner_suppressed` after the fence, `retired: true`, no
  token and zero early releases.

MLX allocator observations and process footprint remain `N/A` for M2.03
(M2.04/M5). No `.gputrace` is captured; the JSONL fence trace is recorded.

## Transition fault matrix

[`transition-faults.csv`](transition-faults.csv) now has one row per original
Task 5 injection plus the review regressions: pre-submit controls, live
post-sampler controls, estimate growth, overflow charge retention, sequence and
result close refusal (shutdown timeout + retry), long pending with and without
cancel, the five poll-timeout control cases, prepare failure, device loss
through both channels and readback, sequence close refusal statuses, blocked
claims while retirement is unresolved, failed-prepare/abort/no-result charge
retention, legacy negotiation, worker thread ownership and destruction after
timeout with and without proof. Every row records expected/observed phase, cursor
delta, lease/charge timeline, terminal count and release proof. The passing
`T-M2-03.engine` and `T-M2-03.quarantine` runs assert zero duplicate terminals,
one fenced release, and zero transient handles in final telemetry after retry.

## Header and link audits

`T-M0-01.core_audit` and `T-M2-02.core_audit` pass on macOS and Linux with the
expanded execution inventory; no MLX include/link or accelerator symbol leaks
into the portable core.

## Deviations and notes

- **Reviewer:** PR #96 re-review by `@skg7on` (comment
  [#issuecomment-7798318949](https://github.com/skg7on/EdgeLLM/pull/96#issuecomment-7798318949))
  requested these six fixes. Local evidence is refreshed at `f5fa104` and
  fixed-head CI run 50036512946 passed at head `241228d`, and backend-owner
  review of the corrected revision `f5fa104` was recorded 2026-12-20 by
  `@skg7on`; the previous review comment
  [#issuecomment-7697364776](https://github.com/skg7on/EdgeLLM/pull/96#issuecomment-7697364776)
  covered `6e47361`.
- Linux evidence was rebuilt locally in the native aarch64 Multipass VM at
  `f5fa104`, and fixed-head GitHub Actions [Linux ARM64 CI run
  50036512946](https://github.com/skg7on/EdgeLLM/actions/runs/50036512946)
  passed at head `241228d` on the same source tree.
- The historical [raw/linux-arm64-tsan-initial-failure-excerpt.log](raw/linux-arm64-tsan-initial-failure-excerpt.log)
  and [raw/trace-validator-red.log](raw/trace-validator-red.log) record earlier
  RED steps. [raw/review-reproduction.log](raw/review-reproduction.log)
  preserves the actual failing pre-fix run at `b0687be` and the fixed probes at
  `f5fa104`.
- Allocator/process footprint evidence belongs to M2.04/M5; installed CLI and
  shared-ledger work remain in their planned later milestones.
