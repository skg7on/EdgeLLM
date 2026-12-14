# M2.03 — Completion adapter, transactional state and fence-backed execution

Issue [#20](https://github.com/skg7on/EdgeLLM/issues/20). Evidence for Task 7 of
the [M2.03 implementation plan](../../../docs/superpowers/plans/2026-12-13-m2-03-fence-backed-execution.md).
This package covers the PR #96 review fixes and refreshed qualification.

## Status

**`PASS`** — all eight macOS `T-M2-03` cases pass on debug and release, the full
macOS debug suite passes 72/72, and the same seven portable cases pass on all
four Linux ARM64 presets (debug, release, ASan+UBSan, TSan). A fixed-head
GitHub Actions [Linux ARM64 CI run
49282785591](https://github.com/skg7on/EdgeLLM/actions/runs/49282785591)
passed on all four presets on the tested tree.

- **Tested code revision (`revision`)** `6e47361ea785fe4dd57cafa5ae8d9c15c9dcd891`.
  This is the tree built and tested on both hosts. It contains the complete
  PR #96 review fix wave.
- **Evidence revision (`evidence_revision`)** `f4483933276b2d459ed729d89c1e010656e67638` — the
  commit whose tree adds the refreshed raw logs, traces and metadata. A later
  metadata commit pins this value; the raw files did not change between the
  evidence and pin commits, so every `raw[]` digest matches `evidence_revision`.
- **Review fixes carried in `6e47361`** (each linked to its regression test in
  the review-closure table below):
  - Live cancellation, deadline and shutdown controls are rechecked under a
    shared `execution::ControlGate` at the worker's prepared-to-submit decision
    and again at the owner's final publication decision; the gate lock is held
    through the noexcept publication. Pre-submit controls prevent submission
    regardless of scheduling. Post-sampler controls suppress publication with
    unchanged KV/history/RNG and zero new tokens.
  - Device loss is quarantined through either poll status channel, including an
    OK poll carrying `ELLM_COMPLETION_ERROR` and `ELLM_STATUS_DEVICE_LOST`.
  - Physical cleanup is required before successful shutdown. Refused sequence
    and result closes retain their owners and charges, retry child-first, block
    reuse, and keep `shutdown(timeout)` returning timeout until acknowledged.
  - Physical reserve is bound to the owner-approved estimate; any re-estimate
    drift or growth is rejected before reserve/submit with zero backend
    reservations and submissions.
  - Discarded mailbox-overflow candidate KV charges are retained until the
    physical close acknowledgement, preserving already visible tokens and one
    `slow_reader` terminal.
  - The worker polls a known pending event until a terminal fence or genuine
    loss, with a bounded polling interval rather than a fixed attempt limit.
  - The backend session is opened and finally released on the worker thread;
    open, execution and cleanup share one worker thread.
  - Legacy profiles lacking `ELLM_FEATURE_TRANSACTION` are rejected at
    negotiation with `unsupported_capability` before any reserve/estimate/submit.
  - Teardown proof is contingent on stopped work and reclamation of unreachable
    event/result children, verified independently against backend telemetry.
    A lost-event quarantine probe now reaches zero live transient handles after
    retry; destruction after timeout without proof is contained without a
    successful release.
  - MLX observations record fence proof, the owner's commit or suppression
    decision, and physical retirement separately. The cancellation row is
    `owner_suppressed`, never `owner_committed`/published.
  - The trace validator rejects a published MLX decision row without a fence and
    verified-teardown rows with live handles.
- **Original failing lease assertion / reproduction:**
  [raw/review-reproduction.log](raw/review-reproduction.log) records the
  original Task 1 assertions
  (`CHECK(leases_before_fence == 1 && emitted_delta == 0)`,
  `CHECK(leases_after_fence == 0 && releases == 1 && terminals == 1)`), their
  current line locations in `tests/fault/completion_protocol.cpp`
  (`T-M2-03.protocol`), the early-release negative control in
  `T-M2-03.trace`, and the fixed-revision probe outputs.
- **Mac host:** Apple M5, macOS 27.2.1 (26B131), arm64, Apple clang 21.0.0,
  CMake 4.2.3, Ninja 1.13.2, MLX 0.30.5, Metal available. See
  [raw/environment.txt](raw/environment.txt).
- **Linux host:** Multipass VM `leading-tarantula`, Ubuntu 26.04 LTS, aarch64,
  GCC 15.2.0, CMake 4.2.3, Ninja 1.13.2, 4 cores, plus the fixed-head GitHub
  Actions run above. See [raw/linux-arm64-environment.txt](raw/linux-arm64-environment.txt).
- **CMake flags:** macOS presets use `EDGELLM_MLX=ON`, `EDGELLM_TESTS=ON`,
  `EDGELLM_BUNDLE_MLX=ON`; Linux presets use `EDGELLM_MLX=OFF`,
  `EDGELLM_TESTS=ON`.
- **Seed:** 2 (the mock's locked recipe seed).
- **Inputs and digests:** [gate-inputs.json](gate-inputs.json)
- **Gate:** [`gate.json`](gate.json) — decision `PASS`.

## Review closure

| Review item | Fix and regression test |
|---|---|
| 1. Serialize controls with submit/publication | `ControlGate` held at prepared-to-submit and through publication; `test_live_control_after_sampling_suppresses` (cancel + deadline, RNG/KV/history unchanged), `test_live_control_after_sampling_engine`, `test_cancel_before_transfer_blocks_submit`, `test_deadline_before_transfer_blocks_submit`, `test_shutdown_before_transfer_blocks_submit` |
| 2. Device loss through either status channel | `execute_advance` maps ERROR+`DEVICE_LOST` and poll-call loss to quarantine; `test_completion_error_device_lost_quarantines`, `test_device_loss_quarantines` |
| 3. Physical cleanup before shutdown | Child-first `cleanup_pinned` retains refused handles; owner blocks dispatch/reuse and retries; shutdown requires closes/charges/telemetry clean; `test_shutdown_sequence_close_refusal_retries`, `test_result_close_refusal_blocks_reuse_and_shutdown` |
| 4. Enforce approved memory grant | `AdvanceRequest::approved_estimate`; worker rejects drift/growth before reserve and reserves the approved record; `test_estimate_growth_rejected_before_reserve` |
| 5. Overflow KV charge through close ack | Overflow uses the same candidate-charge retention as other discarded candidates; `test_mailbox_overflow_retains_candidate_charge` |
| 6. Long pending polling | Bounded-interval loop until terminal fence/loss; `test_long_pending_without_cancel`, `test_long_pending_with_cancel` |
| Teardown telemetry / cleanup proof | Mock explicit teardown reclaims unreachable events/results; wrapper proof checks telemetry; final telemetry seam verifies transient counts zero; `finish_quarantine`, `test_destruction_after_quarantine_timeout` |
| Legacy profile negotiation | Worker rejects negotiated profiles without `ELLM_FEATURE_TRANSACTION`; `test_legacy_profile_rejected_at_negotiation` |
| Session on worker thread | Session open/final release on the `std::jthread`; `test_session_owned_by_worker_thread` |
| MLX decision/release separated | `FenceStage::fenced` vs `retired`, driver-recorded `owner_committed`/`owner_suppressed`, `retirement_sequence`; `test_cancellation_after_enqueue` asserts `owner_decision: suppressed` and separate fence/retire observations |
| Trace validator controls | `published_without_fence_trace` and `verified_teardown_live_handles_trace` rejected by `T-M2-03.trace` |
| Fault matrix completion | cancel, repeated cancel, deadline, detach and shutdown through poll timeout and matching fence; prepare failure; see `transition-faults.csv` |
| Qualification refresh | All macOS/Linux logs, traces, parity and gate rows regenerated at `6e47361`; CI URL recorded below |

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
| Review reproduction | `edgellm_m2_completion_protocol` / `trace` plus assertion map | `PASS` exit 0 | [raw/review-reproduction.log](raw/review-reproduction.log) |
| Engine trace | `build/macos-arm64-debug/edgellm_m2_engine_transaction --trace artifacts/M2/M2.03/raw/mock.jsonl` | 112 observations | [raw/mock.jsonl](raw/mock.jsonl), [driver](raw/mock-trace-driver.log) |
| Native trace + parity | `build/macos-arm64-debug/edgellm-m2-mlx-fence --trace artifacts/M2/M2.03/raw/mlx-fence.jsonl --parity artifacts/M2/M2.03/parity.json` | 25 observations | [raw/mlx-fence.jsonl](raw/mlx-fence.jsonl), [parity.json](parity.json), [driver](raw/mlx-trace-driver.log) |
| Emitted macOS trace validation | `build/macos-arm64-debug/edgellm_m2_completion_protocol validate artifacts/M2/M2.03/raw/mock.jsonl artifacts/M2/M2.03/raw/mlx-fence.jsonl` | both accepted | [raw/trace-validate.log](raw/trace-validate.log) |
| Linux-prefixed mock trace | `build/linux-arm64-debug/edgellm_m2_engine_transaction --trace artifacts/M2/M2.03/raw/linux-arm64-mock.jsonl` + validate | 112 records accepted | [raw/linux-arm64-mock.jsonl](raw/linux-arm64-mock.jsonl), [driver](raw/linux-arm64-mock-trace-driver.log), [validation](raw/linux-arm64-trace-validate.log) |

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

The fixed-head GitHub Actions [Linux ARM64 CI run
49282785591](https://github.com/skg7on/EdgeLLM/actions/runs/49282785591)
completed successfully on all four presets, including the dedicated seven-case
M2.03 inventory/filter step. The audit runs against the Linux debug
`compile_commands.json` ([raw/linux-arm64-debug-audit.log](raw/linux-arm64-debug-audit.log)).

## Trace and validator

`--trace` on both drivers emits bounded, contiguous JSONL with provenance,
per-kind handle counts, submission/fence/decision/retirement order and root
counts. The engine trace has 112 observations; the native trace has 25 records
covering direct destination tests and the real engine path. Prompt contents,
token IDs and isolation keys are never written.

- **Mock trace:** includes telemetry handle counts on quarantined and verified
  teardown rows, confirms zero transient handles after retry, and records the
  expanded fault matrix (post-sampler controls, estimate growth, overflow
  charge retention, close refusal retries, long pending, poll-timeout control
  matrix, legacy negotiation and destruction after timeout).
- **MLX trace:** records `fence_proven` (submit/fence order and independent
  root counts), `owner_committed`/`owner_suppressed` (driver-observed actual
  owner decision) and `retired` (physical release with `retirement_sequence`)
  as distinct rows. The cancellation path emits `owner_suppressed` only.
- **Validator controls:** `T-M2-03.trace` rejects early release, duplicate
  terminal, lost quarantine charge, missing value root, dropped observation,
  **published MLX decision without a fence**, and **verified-teardown rows with
  live handles**; it accepts fenced abort, verified teardown and suppression.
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
- Cancellation after enqueue records `fence_proven: true`,
  `owner_decision: "suppressed"`, `retired: true`, no token and zero early
  releases.

MLX allocator observations and process footprint remain `N/A` for M2.03
(M2.04/M5). No `.gputrace` is captured; the JSONL fence trace is recorded.

## Transition fault matrix

[`transition-faults.csv`](transition-faults.csv) now has one row per original
Task 5 injection plus the review regressions: pre-submit controls, live
post-sampler controls, estimate growth, overflow charge retention, sequence and
result close refusal (shutdown timeout + retry), long pending with and without
cancel, the five poll-timeout control cases, prepare failure, device loss
through both channels, legacy negotiation, worker thread ownership and
destruction after timeout. Every row records expected/observed phase, cursor
delta, lease/charge timeline, terminal count and release proof. The passing
`T-M2-03.engine` and `T-M2-03.quarantine` runs assert zero duplicate terminals,
one fenced release, and zero transient handles in final telemetry after retry.

## Header and link audits

`T-M0-01.core_audit` and `T-M2-02.core_audit` pass on macOS and Linux with the
expanded execution inventory; no MLX include/link or accelerator symbol leaks
into the portable core.

## Deviations and notes

- **Reviewer:** PR #96 backend-owner review by `@skg7on` (comment
  [#issuecomment-7697364776](https://github.com/skg7on/EdgeLLM/pull/96#issuecomment-7697364776)).
  Every P1 and additional item is closed in `6e47361` with the regression test
  named in the review-closure table; no review item is deferred.
- Linux evidence was collected both in the native aarch64 Multipass VM and in
  the fixed-head GitHub Actions Linux ARM64 workflow (run 49282785591).
- The historical [raw/linux-arm64-tsan-initial-failure-excerpt.log](raw/linux-arm64-tsan-initial-failure-excerpt.log)
  and [raw/trace-validator-red.log](raw/trace-validator-red.log) record earlier
  RED steps; all current failed-run logs above are from `6e47361`.
- Allocator/process footprint evidence belongs to M2.04/M5; installed CLI and
  shared-ledger work remain in their planned later milestones.
