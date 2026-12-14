# M2.03 — Completion adapter, transactional state and fence-backed execution

Issue [#20](https://github.com/skg7on/EdgeLLM/issues/20). Evidence for Task 7 of
the [M2.03 implementation plan](../../../docs/superpowers/plans/2026-12-13-m2-03-fence-backed-execution.md).
This package complements the dense commit, private-write reservation and fenced
native execution delivered by Tasks 1–6.

## Status

**`PASS`** — seven portable cases plus `T-M2-03.mlx_fence` on macOS ARM64 debug
and release, and the same seven portable cases on all four Linux ARM64 presets
(debug, release, ASan+UBSan, TSan). The required predecessor filter passes 17/17
on every preset, including three consecutive TSan reruns with zero
ThreadSanitizer warnings. The task added tracing, validation, audit inventory
and evidence, plus the review-driven production fixes for the TSan residency
race, the per-step dispatch identity, per-event provenance, lease resolution,
charge retirement after close, host-allowance accounting and capability-based
replay.

- **Tested code revision (`revision`)** `40fadc6fa98d5d7614c1744e6de5e4d1d2a45c07`.
  This is the tree built and tested on both hosts. It adds the guarded
  quarantine charge and the strengthened recycle test on top of the
  lease/charge, atomic-budget and provenance fixes.
- **Evidence revision (`evidence_revision`)** `c6968c28b086936d68fb57698dd776c74ce7537e` — the
  commit whose tree adds the refreshed raw logs, traces and metadata. A later
  metadata commit pins this value; the raw files did not change between the
  evidence and pin commits, so every `raw[]` digest matches `evidence_revision`.
- **Production code** `19e739a` (Tasks 1–6) plus `bf592e0`, `2653455`,
  `c73df80`, `e597157`, `cb42bf9` and `40fadc6`, with `1d124f3` superseded:
  - `bf592e0` adds a dedicated leaf `charge_mutex` held by every
    `retained_charge` read/write (publish commit, close/teardown release,
    quarantine retain and the `RequestState` reset) and by the
    `EngineAccess::residency` scan, covering the scripted and device owner
    paths.
  - `2653455` records the claimed dispatch epoch/KV range of the step currently
    claimed for a request and stamps the native terminal count.
  - `1d124f3` first recorded the producing step's epoch/KV range on the mutable
    request control; `c73df80` replaces that with provenance on each
    `TokenEvent`/`TerminalEvent`, stamped at publication from the ticket or
    plan, and reduces the request control to one mutex-guarded dispatch
    snapshot used only by control rows. Both are exposed only through the test
    trace seam.
  - `e597157` resolves every post-claim lease on a non-fenced worker error
    (quarantine for unclassified failures, no-work for proven pre-submit
    paths), makes the lease destructor fail closed, retires a replaced or
    discarded sequence's charge only after the close acknowledgement, skips
    terminal recycling while any close is unresolved, charges the backend
    estimate as reported (no host-allowance subtraction), and recognizes the
    scripted mock's recoverable fault through the negotiated capability
    instead of a literal backend id.
  - `cb42bf9` exposes the budget resident/held-peak counters atomically so the
    test-only total-charge observation is race-free; the owner remains the only
    writer and the checked-reserve predicate is unchanged.
  - `40fadc6` publishes the quarantined candidate charge under `charge_mutex`,
    matching every other retained-charge write, and strengthens the
    replaced-charge test so the terminal recycle gate actually runs (the client
    handle is released and a zero-output successor is admitted).
- **Mac host:** Apple M5, macOS 27.2.1 (26B131), arm64, Apple clang 21.0.0,
  CMake 4.2.3, Ninja 1.13.2, MLX 0.30.5, Metal available. See
  [raw/environment.txt](raw/environment.txt).
- **Linux host:** Multipass VM `leading-tarantula`, Ubuntu 26.04 LTS, aarch64
  kernel 7.0.0-27-generic, GCC 15.2.0, CMake 4.2.3, Ninja 1.13.2, 4 cores. This
  is a native aarch64 guest, not a GitHub-hosted runner; no CI run URL exists
  for this package. See [raw/linux-arm64-environment.txt](raw/linux-arm64-environment.txt).
- **CMake flags:** macOS presets use `EDGELLM_MLX=ON`, `EDGELLM_TESTS=ON`,
  `EDGELLM_BUNDLE_MLX=ON`; Linux presets use `EDGELLM_MLX=OFF`,
  `EDGELLM_TESTS=ON`.
- **Seed:** 2 (the mock's locked recipe seed).
- **Inputs and digests:** [gate-inputs.json](gate-inputs.json)
- **Gate:** [`gate.json`](gate.json) — decision `PASS`.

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
| Core audit | `ctest --preset macos-arm64-debug -V -R '^T-M2-0[12][.]core_audit$'` | `PASS`, 128 compile units | [raw/core-audit-m2.log](raw/core-audit-m2.log), [raw/core-audit-m0.log](raw/core-audit-m0.log) |
| Engine trace | `build/macos-arm64-debug/edgellm_m2_engine_transaction --trace artifacts/M2/M2.03/raw/mock.jsonl` | 76 observations | [raw/mock.jsonl](raw/mock.jsonl), [driver](raw/mock-trace-driver.log) |
| Native trace + parity | `build/macos-arm64-debug/edgellm-m2-mlx-fence --trace artifacts/M2/M2.03/raw/mlx-fence.jsonl --parity artifacts/M2/M2.03/parity.json` (target `edgellm_m2_mlx_fence`) | 10 observations | [raw/mlx-fence.jsonl](raw/mlx-fence.jsonl), [parity.json](parity.json) |
| Emitted trace validation | `build/macos-arm64-debug/edgellm_m2_completion_protocol validate artifacts/M2/M2.03/raw/mock.jsonl artifacts/M2/M2.03/raw/mlx-fence.jsonl` | both accepted | [raw/trace-validate.log](raw/trace-validate.log) |

## Linux ARM64

The four presets were configured with `-DEDGELLM_MLX=OFF`, built from scratch
and run in the Multipass VM on the tested revision. Each row requires exactly
seven portable `T-M2-03` cases and no MLX case.

| Preset | Status | Evidence |
|---|---|---|
| `linux-arm64-debug` | `PASS` 7/7 | [log](raw/linux-arm64-debug-m2.03.log), [inventory](raw/linux-arm64-debug-m2.03-inventory.log) |
| `linux-arm64-release` | `PASS` 7/7 | [log](raw/linux-arm64-release-m2.03.log), [inventory](raw/linux-arm64-release-m2.03-inventory.log) |
| `linux-arm64-asan` | `PASS` 7/7 (ASan+UBSan) | [log](raw/linux-arm64-asan-m2.03.log), [inventory](raw/linux-arm64-asan-m2.03-inventory.log) |
| `linux-arm64-tsan` | `PASS` 7/7, zero warnings | [log](raw/linux-arm64-tsan-m2.03.log), [inventory](raw/linux-arm64-tsan-m2.03-inventory.log) |

The predecessor filter `^T-(M0-06[.]|M1-05[.]cursor|M1-06[.]sampler|M2-0[12][.])`
passes 17/17 on every preset
([debug](raw/linux-arm64-debug-predecessor.log),
[release](raw/linux-arm64-release-predecessor.log),
[asan](raw/linux-arm64-asan-predecessor.log),
[tsan](raw/linux-arm64-tsan-predecessor.log)). Under TSan the
`T-M2-01.queues` case also passes 1/1 three consecutive times with zero
ThreadSanitizer warnings ([repeat](raw/linux-arm64-tsan-predecessor-repeat.log)).
The M2.03 audit runs against the Linux `compile_commands.json` and passes with
the expanded inventory ([raw/linux-arm64-debug-audit.log](raw/linux-arm64-debug-audit.log)).

[`.github/workflows/linux-arm64-ci.yml`](../../../.github/workflows/linux-arm64-ci.yml)
gains a dedicated M2.03 step that, on all four presets, asserts the inventory is
exactly `{commit, engine, plan, protocol, quarantine, submission, trace}`, fails
on a non-zero exit or a missing/skipped count (`100% tests passed, 0 tests
failed out of 7`), rejects any `mlx` case on Linux, and then runs the verbose
filter. The existing M2.02 step still asserts exactly eight portable cases.

## Trace and validator

`--trace <path>` on `edgellm_m2_engine_transaction` runs the complete engine and
quarantine matrix; `--trace <path>` on `edgellm_m2_mlx_fence` runs the complete
native matrix. Each writes bounded, monotonically sequenced JSONL with
`serial, instance, slot, generation, epoch, produced, phase, cursor_before,
cursor_after, leased, resident, pending, disposition, path, time_ns`, per-kind
handle counts, submission/fence order and root counts. `instance` names the
independent engine (or direct-destination test); `slot`/`generation` are the
real `RequestKey`. `produced` is 1 only when the observation came from a
claimed execution step: `epoch` and the cursor range are then that step's
provenance, stamped on the `TokenEvent`/`TerminalEvent` itself at publication.
A produced row therefore names the step that created it even when a later step
publishes on the same request. Control, pre-dispatch and direct-API rows carry
`produced: 0`; `epoch` and the range are then the claimed dispatch identity
(the mock driver) or the plan identity (the native driver), and are 0 where no
step was ever claimed. `cursor_before`/`cursor_after` are the KV commit range
of the named step: the mock driver records `prior_kv` ->
`prior_kv + query_count` and the native driver records `prior_kv` ->
`prior_kv + q_len` (its per-chunk prefill observations are contiguous across
chunks). Both are the request's committed-KV range, not the emitted token
position. Prompt contents, token IDs and isolation keys are never written. The
writer owns the serial, stamps the monotonic clock, refuses to exceed 65536
records and reports any short write. The validator detects a non-contiguous
sequence (a lost earlier/middle observation) from the record stream, rejects a
produced row below epoch 2, a token row with no producing step, two observations
of one step with different KV ranges, an older epoch, and a later step that does
not continue the committed KV (except a replay restart from 0). A post-hoc
truncated tail is not detectable from the records alone, which is why the
writer's short-write/bound checks and the driver's `ok()` / count also gate
qualification.

- `raw/mock.jsonl` — 76 observations from the engine/quarantine matrix. Serials
  are contiguous; no terminal is duplicated, no live record is released and no
  quarantine loses its charge.
- `raw/mlx-fence.jsonl` — 10 observations: full and split prefill, decode,
  cancellation, and the missing-V and skipped-synchronization controls, with
  `submit_sequence < fence_sequence < decision_sequence` on every published
  path.

`T-M2-03.trace` (`edgellm_m2_completion_protocol trace`) is the independent
validator. It is a pure function of records and counts observations itself. The
required controls are verbatim:

```cpp
CHECK(!accepts(early_release) && !accepts(double_terminal));
CHECK(!accepts(lost_charge) && !accepts(missing_value_root));
CHECK(accepts(fenced_abort) && accepts(verified_teardown));
```

**RED** — with the incomplete checker (validator stubbed to accept), the four
corrupted replay prefixes and the lost-observation case were all accepted:
seven failures ([raw/trace-validator-red.log](raw/trace-validator-red.log)).

**GREEN** — with the real validator, early release, duplicate terminal, lost
quarantine charge, missing V root and a lost earlier observation are rejected,
while a fenced abort, a verified teardown and a suppression are accepted
([raw/trace-validator-green.log](raw/trace-validator-green.log)). The controls
run in release builds too (`macos-arm64-release` focused run), and both emitted
traces pass the same validator
([raw/trace-validate.log](raw/trace-validate.log)).

`T-M2-03.trace` also owns the produced-epoch regression. It constructs the
canonical overflow prefix (token at epoch 2, KV 0 -> 2; terminal at epoch 3,
KV 2 -> 3), then proves the checker rejects the pre-fix mislabel where the
prefill token carries the overflow step's epoch and range, a token at the
admission epoch or with no producing step, a produced terminal at epoch 0 and a
later epoch that does not continue the KV. When the emitted evidence is
validated, the overflow shape is pinned independently of the filename: the only
`slow_reader` case must have serial 38 as its token (epoch 2, KV 0 -> 2) and
serial 39 as its terminal (epoch 3, KV 2 -> 3). Relabelling serial 38 to the
pre-fix shape makes `validate` exit non-zero with
`first produced step starts at KV 2` and `produced-epoch regression failed`
([raw/trace-validator-epoch-red.log](raw/trace-validator-epoch-red.log)); the
unmodified evidence is accepted as above.

The synthetic prefixes prove the validator. In the driver traces, terminal
phases release the engine lease (the mock pre-terminal snapshots show the held
lease and charge), and an MLX destination observation holds no engine command
lease, so `leased` is 0 there; the validator's live-lease rule applies only to
the mock's live-phase snapshots.

## Transition fault matrix

[`transition-faults.csv`](transition-faults.csv) has one row per Task 5
injection (rejection, exception/missing/foreign/stale event, device loss,
completed-error, partial/wrong-epoch/stale/duplicate result, read/sample
failure, close refusal, pre-submit estimate/reserve failure) plus the mailbox,
shutdown and pause-point scenarios. It also records the whole-branch fixes: a
post-acceptance worker exception, the recoverable one-shot invalid source and
its repeated fatal form, a replaced source whose close is refused, the
host-allowance accounting, and the fail-closed lease destructor. Each row
records the expected and observed phase, terminal status, cursor delta, lease
and charge timeline, terminal count and release proof. The passing
`T-M2-03.engine` and `T-M2-03.quarantine` runs are the evidence: zero premature
reuse and zero duplicate terminals across the matrix. The cases that assert a
backend drain (verified teardown, refused-close retry and the real step rows)
observe zero live plans, events, results, reservations and sequences after the
worker acknowledges
([raw/macos-arm64-debug-verbose.log](raw/macos-arm64-debug-verbose.log));
that observation is not claimed for every row.

## Native MLX parity

[`parity.json`](parity.json) records per path the expected and available K/V
counts, publish/suppress decision, ordered enqueue/sync/availability/decision,
per-layer tolerance outcome and greedy agreement:

- Full prefill + decode and split 3/3/2 prefill + decode both publish every
  expected K and V root (2/2 per step) and match the double-precision CPU
  reference and locked oracle within `abs(actual-ref) <= 0.05 + 0.05*abs(ref)`;
  greedy IDs are `[173, 93]` at positions 8 and 9.
- The missing-last-V control withholds publication with `available_v = 1` of 2;
  the skipped-synchronization control withholds publication with 0 roots
  available. Both report `internal_invariant` from `observe`.
- Cancellation after enqueue drains with a cancelled terminal, no token and zero
  early releases.

MLX allocator observations and process footprint are recorded separately and
are `N/A` for M2.03 (they belong to M2.04/M5). No `.gputrace` is produced:
`edgellm_m2_mlx_fence` exposes the JSONL fence trace, not `MTLCaptureManager`;
the existing `T-M0-02.trace` and `T-M1-08.trace` tests still cover the capture
path.

## Header and link audits

The extended audit adds `src/execution/{completion,device_worker,plan,reservation}.cpp`
and `src/state/sequence_state.cpp` to its real and synthetic inventories while
keeping the missing-translation-unit and accelerator-leakage controls. It passes
over 128 compile units on macOS and over the Linux tree, after rejecting
synthetic MLX include, MLX link, missing-execution-TU, libmlx dependency, Python
dependency and accelerator-symbol inputs
([raw/core-audit-m2.log](raw/core-audit-m2.log),
[raw/linux-arm64-debug-audit.log](raw/linux-arm64-debug-audit.log)).

## Deviations and notes

- **Production changes.** Besides the tests, audit, CMake test registration and
  CI workflow, narrow fixes land on the task branch:
  `bf592e0` adds the dedicated retained-charge mutex that synchronizes
  `EngineAccess::residency` with every owner write of `retained_charge`
  (including the `RequestState` reset); `2653455` records the claimed dispatch
  epoch/KV range; `c73df80` moves the producing epoch/KV range onto each
  published event and makes the dispatch identity a single guarded snapshot;
  `e597157` fixes lease resolution and charge retirement after a close (see
  above); `cb42bf9` makes the budget counters atomically observable for the
  test seam only; and `40fadc6` guards the last quarantine-charge write and
  strengthens the recycle regression. None changes lifecycle semantics beyond
  the documented transaction rules. `1d124f3`'s request-level event identity is
  superseded by `c73df80`.
- **TSan race fixed in the new seam.** The whole-branch test that reads the
  total budget charge exposed an unsynchronized read of the budget's plain
  counters. `cb42bf9` converts the resident and held-peak counters to atomics;
  the owner remains the only writer and the checked-reserve predicate is
  unchanged. The TSan M2.03 filter, predecessor filter and three queue reruns
  all report zero warnings.
- **TSan races fixed.** Two races were exposed and closed. (1) The first trace
  driver sampled `EngineAccess::residency` immediately after a terminal poll
  while the owner released the charge; the residency seam is now synchronized
  (see below), so completion rows carry a pre-publication charge snapshot. An
  excerpt is retained as
  [`raw/linux-arm64-tsan-initial-failure-excerpt.log`](raw/linux-arm64-tsan-initial-failure-excerpt.log).
  (2) The required predecessor filter exposed a production race:
  `recycle_terminals` moves a `RequestState` while `EngineAccess::residency`
  reads `retained_charge`. Commit `bf592e0` adds a dedicated retained-charge
  mutex held by every `retained_charge` read/write (publish commit,
  close/teardown release, quarantined retain and the `RequestState` reset) and
  by the `residency()` scan. It is a leaf lock: no ingress, table, budget or
  control accessor is nested under it. This covers the device owner path too,
  because every write takes the mutex regardless of which owner loop runs. TSan
  now passes the predecessor filter 17/17, the M2.03 filter 7/7, and the queues
  case 3/3 with zero warnings.
- **Numeric parity errors.** `parity.json` and the verbose log carry the numeric
  maximum absolute error for K/V and selected logits on every compared path,
  plus the full selected logits for the direct and native emitting steps; the
  fault controls record their expected/available root counts.
- **Linux is a Multipass VM**, not a GitHub runner; the CI workflow change is
  structurally verified but the four-preset rows are local VM evidence.
- **Reviewer:** the Task 7 review and the final whole-branch review are
  complete; this refresh records the resulting fixes and re-run evidence. The
  milestone result and M2.04 handoff are recorded in the milestone plan.
