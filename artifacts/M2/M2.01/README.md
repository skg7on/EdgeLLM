# M2.01 — Request table, owner loop and bounded ingress

Issue [#18](https://github.com/skg7on/EdgeLLM/issues/18). Owner A (runtime).
Pull request [#87](https://github.com/skg7on/EdgeLLM/pull/87).

## Status

The two defects from the [acceptance review](https://github.com/skg7on/EdgeLLM/issues/18#issuecomment-7662536202)
at `e1a9ea5` are closed. Their regressions pass on macOS ARM64 debug and
release and on Linux ARM64 debug, release, ASan/UBSan and TSan in
[CI run 49047295380](https://github.com/skg7on/EdgeLLM/actions/runs/49047295380)
(the [Linux ARM64 workflow](../../../.github/workflows/linux-arm64-ci.yml)
now runs `T-M2-01` explicitly on every preset).

- **Tested revision:** `1ffd4c3718517db9e7b30907569632b889e4b312`
- **Defect baseline:** `e1a9ea5`
- **Host:** Apple M5, macOS 27.2.1 (26B131), arm64, Apple clang 21, CMake 4.2.3,
  Ninja 1.13.2. See [raw/environment.txt](raw/environment.txt).
- **Gate:** [`gate.json`](gate.json)

## Defects closed

### 1. An idle owner could leave its last slot unavailable

`RequestHandle::reset` released the client reference without waking the owner,
and recycling only ran at the end of an owner turn. With every slot terminal
but not yet recycled, a rejected `submit` could not trigger another turn.

The engine now shares a weak `OwnerWake` state with each request. A live
release sets the persistent work flag under the owner's mutex and signals, so
an idle owner recycles the slot with no submit, cancel or shutdown. Recycling
stays on the owner under the control-publication lock, requires a terminal
phase with zero client references and zero execution leases, and clears the
control and request state before the lock is released. `submit` also wakes on
rejection as a fallback.

### 2. A delayed completion could remain unread until shutdown

The step source had no notification path into the owner wait. The engine now
binds the same lifetime-safe wake handle to the step source and the injected
clock. An asynchronous source publishes into bounded storage, releases its own
lock, then signals. A manual-clock advance signals the same way. The owner
re-samples the clock on wake, processes cancellation and expiry, and resolves
a Draining lease exactly once without publishing another terminal. Resolved
deadlines are excluded from the next wait, so an expired request cannot spin
the owner.

The control vector is read only through locked helpers, and `cancel` wakes
after dropping the control lock, keeping the lock order acyclic.

## Tests

| Test | Command | Status | Evidence |
| --- | --- | --- | --- |
| `T-M2-01.lifecycle` | `ctest --preset macos-arm64-debug -R '^T-M2-01[.]'` | `PASS` | [raw/macos-arm64-debug-m2.01.log](raw/macos-arm64-debug-m2.01.log) |
| `T-M2-01.queues` | same | `PASS` | same |
| Release preset | `ctest --preset macos-arm64-release -R '^T-M2-01[.]'` | `PASS` | [raw/macos-arm64-release-m2.01.log](raw/macos-arm64-release-m2.01.log) |
| Full debug suite | `ctest --preset macos-arm64-debug` | `PASS` 55/55 | [raw/macos-arm64-debug-full-suite.log](raw/macos-arm64-debug-full-suite.log) |
| 20-run stability | both binaries, 20 consecutive runs each | `PASS` | [raw/stress-20-runs.log](raw/stress-20-runs.log) |

New regressions in `tests/integration/engine_queues.cpp`:

- `idle_release_recycles_last_slot` — a barrier confirms the owner is parked;
  dropping the last handle must free the only slot before any replacement
  submit. Both release orders are covered, and a submit is rejected while
  either the lease or the client reference remains.
- `delayed_eos_wakes_idle_owner` — EOS published while the owner is parked and
  immediately after dispatch is readable before shutdown; cancel-first and
  deadline-first fences emit no late token and no second terminal.
- `test_handle_outlives_engine` — a surviving handle is destroyed after the
  owner is gone; its wake reference is weak.
- `test_saturated_channels_single_terminal` — acceptance 1 below.
- `run_replay_script` — acceptance replay below; two fresh engines compare
  normalized events and final resource counts under an injected clock.

`tests/unit/engine_fixture.hpp` now tracks emitted tokens per slot generation,
so a recycled slot never inherits its predecessor's progress.

## Acceptance 1 — saturated channels, one terminal

[`test_saturated_channels_single_terminal`](../../../tests/integration/engine_queues.cpp)
holds the first dispatch inside the step source, then fills the ingress to both
its count and byte caps (`2/2` commands, `12/12` bytes), submits a third
request that is rejected with `backpressure` and no ID, fills A's one-token
mailbox, cancels A twice, advances the clock past B's deadline, delays the
fences for A and B, and blocks a poller on C during shutdown.

Observed: A delivers its queued token FIFO before exactly one `cancelled`
terminal; B delivers exactly one `deadline` terminal; C's blocked poller wakes
with the `shutdown` terminal; the first shutdown times out while C's lease is
outstanding and the retry succeeds only after the delayed fence. Every accepted
ID has exactly one terminal and a closed stream afterwards.

Measured peaks and caps are in [watermarks.json](watermarks.json).

## Acceptance 2 — bounds and identity

- Count and byte peaks equal their configured caps; a rejected submission
  exposes no ID (`watermarks.json`).
- A retired external ID cannot reach the slot's successor
  (`idle_release_recycles_last_slot`); stale internal `{slot, generation}`
  keys, generation retirement before wrap, epoch exhaustion, ID exhaustion and
  both release orders are pinned by `T-M2-01.lifecycle`
  (`tests/unit/request_lifecycle.cpp`).
- The full transition matrix is recorded in [transitions.csv](transitions.csv).

## Replay and race

Two independent runs of a fixed script under `ManualClock` and a released step
source produce the identical normalized trace
`tok 1 50 2 | term 1 1 | term 2 4 | term 3 0 | res 3 3 0 0 | final 0 0 0 0`
and identical final counts ([replay.json](replay.json)). The concurrent
submit/cancel race, including duplicate cancellation, passed every one of the
20 stress runs without a missing terminal.

## Red to green

The two named regressions were run at `e1a9ea5` with only the observer seams
(idle flag and residency snapshot) added: each of three independent runs
recorded 8 assertion failures covering both release orders, the parked and
dispatch-adjacent EOS wakes, and the fence-first lease drain.

- [raw/red-probes-run1.log](raw/red-probes-run1.log)
- [raw/red-probes-run2.log](raw/red-probes-run2.log)
- [raw/red-probes-run3.log](raw/red-probes-run3.log)

## Linux ARM64 and sanitizers

[CI run 49047295380](https://github.com/skg7on/EdgeLLM/actions/runs/49047295380)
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
row above supplies the race evidence.

## Handoff

- Preemption decision and detach accounting remain with the M3 scheduler; M2.01
  only pins the `Preempted → Queued` transitions at the table level.
- Real device fences belong to M2.03; the step source here is scripted.
