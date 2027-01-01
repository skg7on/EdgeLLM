# M2.04 — Budget governor and reservation ledger

Issue [#21](https://github.com/skg7on/EdgeLLM/issues/21). Evidence for the
[M2.04 implementation plan](../../../docs/superpowers/plans/2026-12-27-m2-04-memory-ledger-and-pressure.md)
and the [M2.04 detailed package](../../../docs/implementation/detailed/M2-engine-memory.md#m204--budget-governor-and-reservation-ledger).

> **Raw evidence pruned.** Raw logs, JSONL observations, inventories and
> environment dumps are not kept in the working tree. This directory retains the
> summary evidence: `gate.json`, `gate-inputs.json`, `README.md`,
> `accounting.json`, `pressure.json`, `footprint.json` and `capacity.json`, with
> the `raw[]` digest manifest in `gate-inputs.json`. The raw snapshot remains in
> git history at `c02d3ea6cc668460488c496f8efbb86a8edd2af7` and is reproducible from the recorded commands
> (`git show c02d3ea6cc668460488c496f8efbb86a8edd2af7:artifacts/M2/M2.04/raw/<path>`). The earlier review raw
> snapshot remains at `d20f2f2d900e32e388b2ed4814b8b2ca01a87ab7`, and the pre-review raw
> snapshot remains at `5552d8abf38c10e713c1373f5a5a5abeb0d6abe4`.

## Status

**`PASS`** (self-verified) — all eight macOS `T-M2-04` cases pass on
`macos-arm64-debug` and `macos-arm64-release`, the 20 predecessor cases in the
regression filter pass on both presets, and the seven portable cases pass on all
four Linux ARM64 presets in fixed-head GitHub Actions [Linux ARM64 CI run
53114130909](https://github.com/skg7on/EdgeLLM/actions/runs/53114130909) at the same head.

- **Tested code revision** `92b39844b55458d73fbb6c7980ac5196ba97f1f6`.
- **Evidence revision** `c02d3ea6cc668460488c496f8efbb86a8edd2af7` — raw snapshot commit; later metadata commit pins it.
- **Targets** `apple-m5` (required by the catalog for M2.04) and `linux-arm64`
  (portable mock/CPU invariants independently established).
- **Review state** PR #111 review findings from both rounds are fixed and merged
  to `main` as `d661b88`; issue #21 tracks acceptance closeout. Milestone rollup
  is left to M2 exit.

## Implementation summary

- **Reservation ledger (Tasks 1–2).** `Ledger` admits `resident + pending + new
  resident/temporary/margin` and `occupied + held + requested` slots with checked
  arithmetic before publishing either delta. Reservations are move-only grants in
  a bounded generation-tagged table; `prepare` validates a whole allocation report
  by backing identity (aliases, shared arenas, class changes, contradictory sizes,
  generation conflicts including same-batch slot reuse) before moving materialized
  bytes pending→resident once, transferring granted KV slots and settling unused
  balances at publication. Unpublished preparations retire survivors; reclaim
  requires zero refs, zero leases and a fenced/no-work proof with physical release
  or verified context destruction, checks every reclaim result and sweeps retiring
  records under the verified teardown proof. A fixed graph cache bounds bytes and
  entries independently.
- **Memory-report extension (Task 3).** `ELLM_FEATURE_MEMORY_REPORT` reuses the
  telemetry slot for `quote_load`, ordered `changes` and availability-flagged
  `sample`; `MemoryReport::from` validates sizes, tags, reserved fields,
  pointer/count pairs, owner, generation and monotonic serials. A required
  extension is refused before model load when the table lacks it while first-fit
  negotiation still skips an unsatisfiable alternative for a later compatible
  choice; legacy telemetry is unchanged. `mock`, `cpu_ref` and `mlx` report
  modeled allocations; MLX reports a separately flagged reserved execution
  envelope, a verified-zero separately owned Metal capacity and its largest shard
  header frame as the load staging temporary.
- **Startup and dense transaction (Tasks 4–5).** The bootstrap owner builds the
  ledger, reserves the bounded host baseline H before pools exist, lets the worker
  probe and return a load quote, approves the load grant before weight payloads
  and reconciles backend load records (every allocation must be attributed to the
  loaded model and at least one must exist). H charges the actual `TokenEvent` +
  `TerminalEvent` mailbox cells, the per-device tracker and simultaneous worker
  report buffers, and ledger grant/allocation/publication/retirement rows sized
  from the request slots. The ledger slot limit is `slots + 1` for
  retained roots plus one transient candidate. The dense step acquires a grant
  after staging, reconciles worker memory-change reports before publication (a KV
  fact is mandatory; HOST bytes are bounded by the baseline; ALLOCATOR_RETAINED is
  charged as resident; KV bounded by approved resident/slots, EXECUTION by
  temporary; missing, malformed, foreign-owner or unauthorized records enter
  containment with exposure recorded separately and no emission) and carries
  charge sets through request state, deferred closes and cleanup. Worker
  CHANGES/SAMPLE replies are validated through `MemoryReport::from` before copying
  or acknowledging serials; buffers hold the 256-record protocol bound.
- **Pressure policy (Task 6).** `BudgetGovernor` provides hysteresis (high/low
  footprint bytes, OS warning/critical, resume only on a fresh normal sample
  strictly below low after safety blocks clear). Pausing publishes at ingress
  with typed backpressure before ID assignment; the owner rechecks raced requests.
  Unavailable remediation stages are recorded; an explicitly designated
  low-priority fenced Runnable victim is preempted via `SequenceState::preempt`
  and replayed after its closed root is acknowledged; a proofed charge is
  reclaimed immediately on close even while another cleanup is pending.
- **Qualification (Task 7).** `T-M2-04.cycles` runs 100 fixed mock cycles with
  exact ledger/backend reconciliation; `T-M2-02.mlx_registration` and
  `T-M2-04.footprint` exercise real MLX reports and the Mac memory series.

## Checks and evidence

| Check | macOS debug/release | Linux ARM64 CI (4 presets) | Summary |
|---|---|---|---|
| `T-M2-04.budget` | PASS | PASS | `accounting.json` |
| `T-M2-04.identity` | PASS | PASS | `accounting.json` |
| `T-M2-04.report` | PASS | PASS | `accounting.json` |
| `T-M2-04.load` | PASS | PASS | `accounting.json` |
| `T-M2-04.transaction` | PASS | PASS | `accounting.json` |
| `T-M2-04.pressure` | PASS | PASS | `pressure.json` |
| `T-M2-04.cycles` | PASS | PASS | `accounting.json` |
| `T-M2-04.footprint` | PASS (Apple only) | N/A (Apple-only target) | `footprint.json` |

Mac inventories contain the seven portable cases plus `T-M2-04.footprint`.
Acceptance logs: 8/8 passed on both debug and release; regression logs: 20/20
passed (`^T-M2-0[123][.]|^T-M1-02[.]budget$`). Linux inventories contain exactly
`budget, cycles, identity, load, pressure, report, transaction` and `7/7` passed
in debug, release, ASan/UBSan and TSan (`raw/linux-arm64-ci-m2.04.log`).

### Accounting highlights (`accounting.json`)

- Dense overlap timeline 70 → 100 → 100 → 90 → 70 bytes matches the exact
  pending→resident transfer, residual settlement, retiring subset and reclaim.
- Exact 100-byte cap accepts the 20+6+4 replacement, rejects 101 bytes and a
  missing slot without changing the snapshot; two competing 30-byte grants admit
  exactly one in both service orders (peak 100); amendments, overflow, table
  exhaustion and generation wrap fail closed.
- The injected 20-vs-21 candidate in `T-M2-04.transaction` records one violation
  and 21 bytes of exposure separately, closes admission and emits nothing; the
  missing-KV and malformed/misattributed/oversized-report controls likewise
  suppress output with one recorded violation.
- 100 mock cycles: ledger peak high-water 161312 bytes (cap 1048576), backend
  live peak 2968 bytes, max slots 1 (limit 5), no first mismatch; every drain
  returns to the exact idle baseline and every unload to the host baseline; the
  512-byte retained pool stays at 576 live bytes across 100 cycles and returns to
  zero on explicit reclaim. Committed-prefix replay and single-slot decode are
  covered by dedicated regressions.

### Pressure (`pressure.json`)

Hysteresis series 89/90/89/71/70/69 → open/paused/paused/paused/paused/open;
warning/critical below low pauses; stale or unavailable recovery never resumes;
a safety block blocks recovery until cleared. Engine vectors cover
backpressure-before-ID, preemption replay equal to the uninterrupted stream,
cancellation while paused, no victim without designation, no resumption before
the close acknowledgement, repeated samples without progress and idle wake. The
Mac simulated-pressure exercise (`high=2`, `low=1`) is labelled as an
owner-injected synthetic sample, not a real macOS reading.

### Mac footprint (`footprint.json`)

Separate columns are never summed: owner ledger (W/K/X/H/A, pending components,
retiring, slots, peak, limits, pressure action), MLX allocator active/cache/peak
with peak-reset boundaries, verified-zero native Metal capacity, and macOS
footprint/pressure/swap/physical RAM from the Apple-private sampler with OS/SDK
labels. Owner tracked bytes are identical across the 10 measured cycles in every
phase; MLX active returns to 0 at idle and after trim (cache residue at unload
is cleared by the explicit trim); process footprint (~57 MB) exceeds tracked
bytes (185264 bytes at decode, MLX active 74080) because of the MLX/Metal runtime,
allocator retention and runtime pages, and decays from ~57.7 MB at unload to
~12.8 MB after 5 s. Required columns are validated; a missing reading fails
rather than reporting zero.

## Deviations and limits

- Optional overlap/speculation, idle scratch trimming and prefix-cache eviction
  do not exist in this profile; the governor records those stages as unavailable
  and proceeds to victim preemption or a recorded no-victim outcome.
- Preemption eligibility requires explicit low-priority designation
  (`EngineAccess::designate_low_priority`); undesignated sessions are never
  victims.
- Linux ARM64 presets were run by the fixed-head GitHub Actions workflow, not a
  local Linux host; all four presets passed `7/7` at head `92b39844b55458d73fbb6c7980ac5196ba97f1f6`. An earlier
  CI run (52752323167) exposed a TSan data race in `Ledger::snapshot`; it was
  fixed by a leaf ledger mutex and every later same-head rerun is clean.
- The max code review of PR #111 found 13 important and 2 minor issues in replay /
  preemption charge identity, slot and table sizing, report reconciliation and
  validation, teardown reclaim, startup wake ordering, MLX staging quote and
  first-fit negotiation; all were fixed in `717d4bf9c1352277cb5cfdb5932c7a737ddec385`. The
  second review round found six further issues in failed-startup closure, failed
  staging reports, execution release proofs, overlapping prepared aliases,
  CPU staging buffer capacity and device-closure retry ownership; all were fixed
  in `92b39844b55458d73fbb6c7980ac5196ba97f1f6` with regression coverage in the
  refreshed raw acceptance logs (the earlier task red controls remain preserved
  in `raw/red-controls.json`).
- The Mac footprint series uses the tiny dense MLX fixture, not an installed
  Qwen checkpoint; `capacity.json` marks installed Qwen rows `NOT_RUN` and tiny
  fixture rows do not qualify them.
- The reporting path was checked by withholding the Mac footprint series from a
  scratch copy of the raw manifest: the footprint row becomes `NOT_RUN` and the
  package cannot pass (`gate.json` `reporting_path_check`).

## Reproduction

Run the Mac presets from the worktree with the locked interpreter and a fresh
raw output directory per preset:

```sh
root=$(git worktree list --porcelain | sed -n '1s/^worktree //p')
py="$root/.venv/bin/python"
"$py" tools/gates/validate.py catalog
for preset in macos-arm64-debug macos-arm64-release; do
  export EDGELLM_M2_04_RAW_DIR="$PWD/artifacts/M2/M2.04/raw/$preset"
  rm -rf "$EDGELLM_M2_04_RAW_DIR" && mkdir -p "$EDGELLM_M2_04_RAW_DIR"
  cmake --preset "$preset" -DEDGELLM_MLX=ON -DPython3_EXECUTABLE="$py"
  cmake --build --preset "$preset"
  ctest --preset "$preset" -N -R '^T-M2-04[.]' > "$EDGELLM_M2_04_RAW_DIR/inventory.txt"
  ctest --preset "$preset" --no-tests=error --output-on-failure \
    -R '^T-M2-04[.]' --output-log "$EDGELLM_M2_04_RAW_DIR/acceptance.log"
  ctest --preset "$preset" --no-tests=error --output-on-failure \
    -R '^T-M2-0[123][.]|^T-M1-02[.]budget$' \
    --output-log "$EDGELLM_M2_04_RAW_DIR/regression.log"
done
```

Linux ARM64 uses presets `linux-arm64-debug`, `linux-arm64-release`,
`linux-arm64-asan` and `linux-arm64-tsan` with `-DEDGELLM_MLX=OFF` and the exact
`budget, cycles, identity, load, pressure, report, transaction` inventory check
in `.github/workflows/linux-arm64-ci.yml`; the recorded run is 53114130909 at
`92b39844b55458d73fbb6c7980ac5196ba97f1f6`. Red controls (per-task mutations, observed failures and revisions)
are preserved in the raw snapshot at
`c02d3ea6cc668460488c496f8efbb86a8edd2af7:artifacts/M2/M2.04/raw/red-controls.json`.

## Reproduction inputs

`gate-inputs.json` records the tested revision, raw snapshot commit, SHA-256 of
every pruned raw file, hashed code/fixture/profile inputs, commands, toolchain,
seeds (2, 3, 7, 1801 as applicable), sample counts (100 mock cycles, 2 warm-ups +
10 measured MLX cycles) and environment. Verify a pruned raw file with
`git show c02d3ea6cc668460488c496f8efbb86a8edd2af7:artifacts/M2/M2.04/raw/<path>` and compare its SHA-256 to `raw[]`.
