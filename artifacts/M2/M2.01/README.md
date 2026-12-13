# M2.01 — Request table, owner loop and bounded ingress

Issue [#18](https://github.com/skg7on/EdgeLLM/issues/18). Owner A (runtime).
Pull request [#87](https://github.com/skg7on/EdgeLLM/pull/87).

## Status

Both review rounds are addressed. The first review's wakeup defects were fixed
at `46a339d`; the second review's control-versus-completion race, cross-engine
ID reuse and multi-lease dispatch are fixed here. macOS ARM64 debug and release
pass, including 20 consecutive runs of each binary. Linux ARM64 debug, release,
ASan/UBSan and TSan run in the
[Linux ARM64 CI workflow](../../../.github/workflows/linux-arm64-ci.yml); rows
are filled from the PR-triggered run for this revision.

- **Tested revision:** `d8c03209b1dbe3a44894b5a3dc61fcc55002df6a`
- **Review-2 baseline:** `46a339d`
- **Original defect baseline:** `e1a9ea5`
- **Host:** Apple M5, macOS 27.2.1 (26B131), arm64, Apple clang 21, CMake 4.2.3,
  Ninja 1.13.2. See [raw/environment.txt](raw/environment.txt).
- **Inputs and digests:** [gate-inputs.json](gate-inputs.json)
- **Gate:** [`gate.json`](gate.json)

## Review-2 defects closed

### 1. A control could lose to a completion it was racing

The owner sampled time and scanned controls once per turn, then dispatched. A
completion polled in the same iteration was applied with no further check, so a
cancel or expiry that arrived while the first dispatch was outstanding could
still emit a token and replace the terminal.

`apply_result` now rechecks the cancellation flag and the current clock at the
commit decision, before mutating the cursor or mailbox. If a control wins, the
candidate is suppressed: the owner applies the control, publishes its one
terminal, and uses the matching fence only to release the lease. Duplicate
results remain harmless because a later phase check rejects them.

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
| `T-M2-01.lifecycle` | `ctest --preset macos-arm64-debug -R '^T-M2-01[.]'` | `PASS` | [raw/macos-arm64-debug-m2.01.log](raw/macos-arm64-debug-m2.01.log) |
| `T-M2-01.queues` | same | `PASS` | same |
| Release preset | `ctest --preset macos-arm64-release -R '^T-M2-01[.]'` | `PASS` | [raw/macos-arm64-release-m2.01.log](raw/macos-arm64-release-m2.01.log) |
| Full debug suite | `ctest --preset macos-arm64-debug` | `PASS` 55/55 | [raw/macos-arm64-debug-full-suite.log](raw/macos-arm64-debug-full-suite.log) |
| 20-run stability | both binaries, 20 consecutive runs each | `PASS` | [raw/stress-20-runs.log](raw/stress-20-runs.log) |

New review-2 regressions in `tests/integration/engine_queues.cpp`:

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
  ([raw/red-probes-run1.log](raw/red-probes-run1.log) and runs 2–3).
- **Review 2** at `46a339d`: 7 assertion failures covering a late token in both
  control orderings, more than one outstanding lease, and the reused ID
  ([raw/red-control-and-id.log](raw/red-control-and-id.log)); the reviewer
  reproduced each ordering 3/3.

## Linux ARM64 and sanitizers

[CI run 49051632495](https://github.com/skg7on/EdgeLLM/actions/runs/49051632495)
ran `T-M2-01.lifecycle` and `T-M2-01.queues` on all four Linux ARM64 presets;
both tests pass 2/2 on each.

| Preset | Status | Evidence |
| --- | --- | --- |
| `linux-arm64-debug` | `PASS` | [raw/linux-arm64-debug-m2.01.log](raw/linux-arm64-debug-m2.01.log) |
| `linux-arm64-release` | `PASS` | [raw/linux-arm64-release-m2.01.log](raw/linux-arm64-release-m2.01.log) |
| `linux-arm64-asan` | `PASS` | [raw/linux-arm64-asan-m2.01.log](raw/linux-arm64-asan-m2.01.log) |
| `linux-arm64-tsan` | `PASS` | [raw/linux-arm64-tsan-m2.01.log](raw/linux-arm64-tsan-m2.01.log) |

Local macOS sanitizer runs are `NOT_RUN`: the Apple clang 21 ASan/UBSan and
TSan runtimes fault on a trivial program on this host
([raw/sanitizer-host-probe.log](raw/sanitizer-host-probe.log)); the Linux TSan
row supplies the race evidence.

## Handoff

- Preemption/replay scheduling remains with the M3 scheduler; M2.01 pins the
  `Preempted → Queued` transitions at the table level.
- Real device fences belong to M2.03; the step source here is scripted.
