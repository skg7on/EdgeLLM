# M2.01 — Request table, owner loop and bounded ingress

Issue [#18](https://github.com/skg7on/EdgeLLM/issues/18). Owner A (runtime).
Pull request [#87](https://github.com/skg7on/EdgeLLM/pull/87).

> **Raw evidence pruned.** The raw logs, traces and environment dumps that were
> previously referenced below as `raw/...` are not kept in the working tree.
> This directory retains the summary evidence: `gate.json`, `gate-inputs.json`,
> `README.md`, `watermarks.json`, `replay.json` and `transitions.csv`. The raw
> snapshot remains in git history at `cf5360f1eb3151c1a856063d84742f1b5de4bd10`
> and is reproducible from the commands recorded in `gate-inputs.json`.

## Status

The owner checks completion identity, shutdown and deadlines before publishing
output or claiming new work. The tests use scripted completions. Native fence
qualification belongs to M2.03.

- **Tested revision** `b0747b92c2cb35daad7466a8fb36aacf5424853d`
- **Review-3 baseline** `7dadcec`
- **Review-2 baseline:** `46a339d`
- **Original defect baseline:** `e1a9ea5`
- **Host:** Apple M5, macOS 27.2.1 (26B131), arm64, Apple clang 21, CMake 4.2.3,
  Ninja 1.13.2. See `raw/environment.txt`.
- **Inputs and digests:** [gate-inputs.json](gate-inputs.json)
- **Gate:** [`gate.json`](gate.json)

## Review 3

Four regression tests in [engine_queues.cpp](../../../tests/integration/engine_queues.cpp)
failed against `7dadcec` before the runtime changes. The `raw/red-review-3.log`
records nine failed assertions. All four cases pass in the debug and release runs below.

| Case | Expected behavior |
|---|---|
| `test_duplicate_epoch_does_not_publish` | A repeated token and a stale error from the first step leave the next epoch intact. Only tokens 40 and 41 appear at positions 1 and 2, followed by one length terminal. |
| `test_malformed_completion_fails_without_token` | A completion claiming one of two reserved tokens returns a single invariant failure, releases the matching lease and emits no token. |
| `test_shutdown_during_dispatch_suppresses_result_and_redispatch` | Shutdown times out with the source paused. The original fence permits drain without another command. Both the in-flight and queued requests receive shutdown terminals and the queue empties. |
| `test_waiting_request_expires_before_next_dispatch` | When the preceding step advances the clock to the waiting request's deadline, the waiting request expires without a dispatch. |

The single active ticket binds slot, generation, epoch, prior KV and query count.
The owner prepares the cursor update, checks mailbox capacity and verifies the
table transition before exposing output. Shutdown shares the decision lock with
claims and publication. Calls to the step source run outside that lock.

## Review 2

### 1. A control could lose to a completion it was racing

The owner sampled time and scanned controls once per turn, then dispatched. A
completion polled in the same iteration was applied with no further check, so a
cancel or expiry that arrived while the first dispatch was outstanding could
still emit a token and replace the terminal.

`apply_result` now rechecks the cancellation flag and the current clock at the
commit decision, before mutating the cursor or mailbox. If a control wins, the
candidate is suppressed: the owner applies the control, publishes its one
terminal, and uses the matching fence only to release the lease. The active ticket
check also rejects a duplicate when a later epoch is already in flight.

### 2. A retired ID could cancel a new engine's request

Each default `Ingress` started its ID source at 1, so request 1 of a new engine
reused the ID of a destroyed engine's request.

Default `IdSource` construction now shares one process-wide checked counter; the
injectable counter remains for wrap and exhaustion tests. The replay normalizes
IDs by admission order, because raw IDs are globally unique.

### 3. One outstanding device command

The owner dispatched every runnable slot. RFC §14.6 specifies a single
outstanding command by default. Dispatch is now gated on zero outstanding
leases, while admission and control processing continue: B and C become
runnable and their cancels/deadlines progress without a device command.
Draining leases still count as outstanding until a real fence.

## Tests

| Test | Command | Status | Evidence |
| --- | --- | --- | --- |
| `T-M2-01.lifecycle` | `ctest --preset macos-arm64-debug -R '^T-M2-01[.]'` | `PASS` | `raw/macos-arm64-debug-m2.01.log` |
| `T-M2-01.queues` | same | `PASS` | same |
| Release preset | `ctest --preset macos-arm64-release -R '^T-M2-01[.]'` | `PASS` | `raw/macos-arm64-release-m2.01.log` |
| Full debug suite | `ctest --preset macos-arm64-debug` | `PASS` 55/55 | `raw/macos-arm64-debug-full-suite.log` |
| 20-run stability | `ctest --preset macos-arm64-debug --no-tests=error --output-on-failure -R '^T-M2-01[.]' --repeat until-fail:20` | `PASS` | `raw/stress-20-runs.log` |

Earlier regressions in `tests/integration/engine_queues.cpp`:

- `test_control_wins_over_queued_completion` — with A paused inside its first
  dispatch and ingress filled by B and C, cancel-first and deadline-first both
  suppress the queued token completion. The reader sees only the control's
  terminal; at most one lease is ever outstanding.
- `test_retired_id_cannot_cancel_new_engine` — engine A completes request 1 and
  is destroyed; engine B's request has a different ID, and `cancel(old_id)` does
  not touch it.
- `test_seeded_replay` — a seed generates the prompt, length, outcome and
  deadline of four requests. Two fresh engines compare normalized events,
  terminal reasons, lifecycle transitions and expected final counts.

## Acceptance 1 — saturated channels, one terminal

[`test_saturated_channels_single_terminal`](../../../tests/integration/engine_queues.cpp)
holds A's first dispatch inside the step source, fills ingress to both caps
(`2/2` commands, `12/12` bytes), rejects a third request with `backpressure`
and no ID, then unblocks. Admission progresses while A's single command is
outstanding; B and C wait without a lease. A's one-token mailbox delivers its
token FIFO before exactly one `cancelled` terminal. After A's delayed fence, B
dispatches and its advancing deadline produces exactly one `deadline` terminal.
After B's fence, C dispatches; a blocked poller wakes with `shutdown`, the first
drain times out with C's lease outstanding, and the retry succeeds after the
delayed fence.

Measured peaks and caps are in [watermarks.json](watermarks.json): queued
`2/2` commands, `12/12` bytes, and `1` outstanding lease.

## Acceptance 2 — bounds and identity

- Count and byte peaks equal their configured caps; a rejected submission
  exposes no ID (`watermarks.json`).
- A retired external ID cannot reach a same-engine successor
  (`idle_release_recycles_last_slot`) or a request in a new engine
  (`test_retired_id_cannot_cancel_new_engine`).
- Stale internal `{slot, generation}` keys, generation retirement before wrap,
  epoch exhaustion, ID exhaustion and both release orders are pinned by
  `T-M2-01.lifecycle` (`tests/unit/request_lifecycle.cpp`).
- The full transition matrix is recorded in [transitions.csv](transitions.csv).

## Seeded replay and race

The seed `1592598566` deterministically generates four requests: one completes,
one is cancelled and two expire. Two fresh engines produce identical traces:
`final 0 0 0 0 0`, one terminal per request, and the same 15 lifecycle
transitions (`Queued → Runnable → InFlight → terminal`, with `Draining` and
`Fence` for the control outcomes). The full action sequence, event trace,
transition trace and expected counts are in [replay.json](replay.json). The
fixed three-request script remains as a second replay.

The concurrent submit/cancel race, including duplicate cancellation, passed all
20 stress runs with the single-outstanding policy.

## Red to green

- **Review 1** at `e1a9ea5` with observer seams only: 8 assertion failures in
  each of three runs for the idle-release and delayed-completion probes
  (`raw/red-probes-run1.log` and runs 2–3).
- **Review 2** at `46a339d`: 7 assertion failures covering a late token in both
  control orderings, more than one outstanding lease, and the reused ID
  (`raw/red-control-and-id.log`); the reviewer
  reproduced each ordering 3/3.

## Linux ARM64 and sanitizers

[CI run 49053367141](https://github.com/skg7on/EdgeLLM/actions/runs/49053367141)
ran `T-M2-01.lifecycle` and `T-M2-01.queues` on all four Linux ARM64 presets;
both tests pass 2/2 on each.

| Preset | Status | Evidence |
| --- | --- | --- |
| `linux-arm64-debug` | `PASS` | `raw/linux-arm64-debug-m2.01.log` |
| `linux-arm64-release` | `PASS` | `raw/linux-arm64-release-m2.01.log` |
| `linux-arm64-asan` | `PASS` | `raw/linux-arm64-asan-m2.01.log` |
| `linux-arm64-tsan` | `PASS` | `raw/linux-arm64-tsan-m2.01.log` |

Local macOS sanitizer runs are `NOT_RUN`: the Apple clang 21 ASan/UBSan and
TSan runtimes fault on a trivial program on this host
(`raw/sanitizer-host-probe.log`); the Linux TSan
row supplies the race evidence.

## Handoff

- Preemption/replay scheduling remains with the M3 scheduler; M2.01 pins the
  `Preempted → Queued` transitions at the table level.
- Real device fences belong to M2.03; the step source here is scripted.
