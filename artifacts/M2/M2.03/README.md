# M2.03 — Completion adapter, transactional state and fence-backed execution

Issue [#20](https://github.com/skg7on/EdgeLLM/issues/20). Evidence for Task 7 of
the [M2.03 implementation plan](../../../docs/superpowers/plans/2026-12-13-m2-03-fence-backed-execution.md).
This package complements the dense commit, private-write reservation and fenced
native execution delivered by Tasks 1–6.

## Status

**`FAIL` (blocked)** — the M2.03 qualification itself is green: seven portable
cases plus `T-M2-03.mlx_fence` on macOS ARM64, and the same seven portable cases
on all four Linux ARM64 presets, including ThreadSanitizer with zero warnings.
The package is blocked by one required predecessor run: under ThreadSanitizer,
`T-M2-01.queues` reports a deterministic data race between the owner's
`recycle_terminals` (engine.cpp:961) and `EngineAccess::residency`
(engine.cpp:2032). That race is in the production residency test seam and
predates Task 7; this task is not permitted to change production behavior to
make evidence pass, so the honest decision is `FAIL` pending a separate fix.

The task added only tracing, validation, audit inventory and evidence; no
production behavior changed.

- **Tested code revision (`revision`)** `6f88197b55b965c6d98aa44458085b06fee279fe`.
  This is the tree built and tested on both hosts. Its parent is `19e739a`.
- **Evidence revision (`evidence_revision`)** `588c92d4546d001be3b75195e71870694d61ebcb` — the
  commit whose tree adds the raw logs, traces and metadata. A later metadata
  commit pins this value; the raw files did not change between the evidence and
  pin commits, so every `raw[]` digest matches `evidence_revision`.
- **Production code revision** `19e739a` (Tasks 1–6). This task changed no
  `src/`, `backends/`, `include/` or `apps/` file.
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
passes 17/17 on debug, release and ASan
([debug](raw/linux-arm64-debug-predecessor.log),
[release](raw/linux-arm64-release-predecessor.log),
[asan](raw/linux-arm64-asan-predecessor.log)). On TSan it **fails** on
`T-M2-01.queues` with 4–7 data races between `recycle_terminals`
(engine.cpp:961) and `EngineAccess::residency` (engine.cpp:2032); the failure
reproduces 3/3 times ([log](raw/linux-arm64-tsan-predecessor.log),
[repeat](raw/linux-arm64-tsan-predecessor-repeat.log)). This is the package
blocker described below. The M2.03 audit runs against the Linux
`compile_commands.json` and passes with the expanded inventory
([raw/linux-arm64-debug-audit.log](raw/linux-arm64-debug-audit.log)).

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
`serial, slot, generation, epoch, phase, cursor_before, cursor_after, leased,
resident, pending, disposition, path, time_ns`, per-kind handle counts,
submission/fence order and root counts. Prompt contents, token IDs and isolation
keys are never written. The writer owns the serial, stamps the monotonic clock,
refuses to exceed 65536 records and reports any short write, so the driver fails
qualification on a dropped observation.

- `raw/mock.jsonl` — 64 observations from the engine/quarantine matrix. Serials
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
corrupted replay prefixes and the dropped-observation case were all accepted:
seven failures ([raw/trace-validator-red.log](raw/trace-validator-red.log)).

**GREEN** — with the real validator, early release, duplicate terminal, lost
quarantine charge, missing V root and a dropped observation are rejected, while
a fenced abort and a verified teardown are accepted
([raw/trace-validator-green.log](raw/trace-validator-green.log)). The controls
run in release builds too (`macos-arm64-release` focused run).

The synthetic replay prefixes prove the validator; the driver JSONL is a
boundary observation stream checked for contiguity and bounds. The driver
records are not re-interpreted as a full transaction log because a post-terminal
snapshot and an MLX event-release snapshot are accurate observations with no
live lease.

## Transition fault matrix

[`transition-faults.csv`](transition-faults.csv) has one row per Task 5
injection (rejection, exception/missing/foreign/stale event, device loss,
completed-error, partial/wrong-epoch/stale/duplicate result, read/sample
failure, close refusal, pre-submit estimate/reserve failure) plus the mailbox,
shutdown and pause-point scenarios. Each row records the expected and observed
phase, terminal status, cursor delta, lease and charge timeline, terminal count
and release proof. The passing `T-M2-03.engine` and `T-M2-03.quarantine` runs are
the evidence: zero premature reuse, zero duplicate terminals, and zero live
runtime handles after a verified drain
([raw/macos-arm64-debug-verbose.log](raw/macos-arm64-debug-verbose.log)).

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

- **No production change.** The touched files are tests, audit, CMake test
  registration and the CI workflow. The milestone result and M2.04 handoff are
  intentionally left to post-review per the plan.
- **TSan fix.** The first TSan run exposed a latent unsynchronized read in the
  `EngineAccess::residency` test seam: the new trace read it immediately after a
  terminal poll while the owner was releasing the charge. Charge sampling was
  moved off the poll path (pause, clean and quarantine boundaries only); the
  production seam is unchanged and the race is no longer observable from the
  trace driver. An excerpt of the first failing run is retained as
  [`raw/linux-arm64-tsan-initial-failure-excerpt.log`](raw/linux-arm64-tsan-initial-failure-excerpt.log);
  the full first-run log was overwritten by the re-sync to the amended revision.
- **Blocker — predecessor TSan filter.** The required predecessor filter fails
  under ThreadSanitizer on `T-M2-01.queues`. The owner thread moves a
  `RequestState` in `recycle_terminals` (engine.cpp:961) while the main thread
  reads `retained_charge` in `EngineAccess::residency` (engine.cpp:2032). This
  is the unsynchronized production residency seam used by the M2.01 replay test,
  not a Task 7 artifact: this task touched no `src/` file. The fix requires
  synchronizing that seam (or snapshotting the charge under the owner's
  residency lock) and re-running all four presets. It is deliberately not made
  here because the task forbids changing production behavior to make evidence
  pass. Until then the package decision is `FAIL`.
- **Numeric maximum error.** The observer retains host K/V and logits in-process;
  the JSONL does not serialize them, so `parity.json` records the tolerance
  predicate and its pass rather than a numeric maximum.
- **Linux is a Multipass VM**, not a GitHub runner; the CI workflow change is
  structurally verified but the four-preset rows are local VM evidence.
- **Reviewer:** independent task review is pending; this package records the
  implementer's self-review only.
