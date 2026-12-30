# M2.04 Atomic memory reservation ledger and pressure policy implementation plan

> **For agentic workers** Use `superpowers:subagent-driven-development` or `superpowers:executing-plans` to implement this plan task by task. Track each step with its checkbox.

**Goal** Give every engine allocation a single owner-visible charge, admit bytes and slots together, and keep enough information to explain exactly why admission stopped or resumed.

**Architecture** The logical owner runs one ledger across model load, concurrent requests, dense replacement and unload. The device worker reports estimates, allocation identities and release proofs through the draft backend interface. The governor uses those facts for a hard tracked limit and uses pressure observations independently to pause admission.

**Tech stack** C++20, draft backend ABI 1.1, CMake/CTest, Linux ARM64 CPU reference and mock, Apple silicon with MLX 0.30.5 and Metal.

**Spec** [Issue #21](https://github.com/skg7on/EdgeLLM/issues/21) · [Detailed M2.04 package](../../implementation/detailed/M2-engine-memory.md#m204--budget-governor-and-reservation-ledger) · [M2 acceptance](../../implementation/high-level/M2-engine-memory.md#m204--budget-governor-and-reservation-ledger-ab-m20203) · [RFC §§14.1–14.4](../../design/draft/02-detailed-architecture.md#143-reservation-ledger-and-uma-memory-model) · [Execution guide](../../implementation/high-level/00-execution-guide.md)

## Global constraints

- Follow [ADR 0004](../../adr/0004-execution-ownership.md) and [ADR 0005](../../adr/0005-memory-and-capabilities.md). One logical writer, one device worker, one outstanding command. Multiple outstanding grants must be safe even with one writer slot.
- Use checked unsigned arithmetic, move-only ownership, validated factories and typed `Result<T>`. No allocation, callback or fallible operation after the first live mutation of a publication. Never hold an ingress, table, mailbox or accounting lock across a worker wait.
- Keep vendor types and link dependencies private. Preserve M1 standalone `LocalBudget`, M2.02 base layouts, M2.03 lease and quarantine guarantees and default-off optional features. No Python runtime, public ABI freeze, physical paging, installed Qwen qualification or 100,000-operation M2.05 replay here.
- Use a fresh `.claude/worktrees/` checkout on `feat/m2-04-memory-ledger` for implementation. Follow the [repository rules](../../../.claude/rules/), including source headers and PR titles. Start each task with its test, record the failing assertion, then make it pass. Check staged diffs before each commit.
- The fixture sizes, cycle counts and thresholds below are proposed test inputs. Freeze them in `configs/test_profiles/memory.json` before measuring. Product limits require M7 evidence. Never induce OS-wide exhaustion or count swap as capacity.

## Review focus

| Risk | Required regression | Task |
|---|---|---|
| A second request spends the first request's pending peak | Only one of two competing 30-byte grants fits above 60 resident and 10 pending | 1 |
| Two views share storage and an old close arrives after reuse | One charge survives until the final alias and lease retire. A stale generation cannot free its successor | 2 |
| A model fails halfway through loading | Stage and weights are covered before allocation. Partial release leaves an exact residual charge | 3–4 |
| A fence arrives while child cleanup still fails | Keep the affected grant through failed close, teardown retry and forced abandonment | 5 |
| Pressure fluctuates while a request has already emitted output | No rapid re-admission or duplicate output. Controls still make progress | 6–7 |

---

## Starting point and file map

At `755f85f`, [M2.02](../../../artifacts/M2/M2.02/README.md) and [M2.03](../../../artifacts/M2/M2.03/README.md) both record technical `PASS`. Preserve their evidence. M2.03's closure gate lists backend-owner review separately. Request review of the changed lifetime and accounting contract.

| Existing boundary | Change |
|---|---|
| [LocalBudget](../../../src/state/local_budget.hpp) and [StepReservation](../../../src/execution/reservation.cpp) | Reuse the four-field estimate. Put engine grants and physical records in `src/state/{ledger,allocator}`. Keep exclusive write ownership distinct from logical pool occupancy. |
| [BackendRegistry::open](../../../src/execution/capabilities.cpp) and [DeviceWorker](../../../src/execution/device_worker.cpp) | Split device discovery from weight loading. Carry bounded allocation reports through the worker, including cleanup failures. |
| [EngineAccess::start_backend and run_device_step](../../../src/runtime/engine.cpp) | Create the ledger before opening the model. Replace copied estimates in live, deferred and quarantined state with ownership of charges. |
| [SequenceState](../../../src/state/sequence_state.cpp) and [request transitions](../../../src/runtime/request_table.cpp) | Add pressure-driven preemption and explicit resumption through the existing replay path. |
| [Portable tests](../../../cmake/tests/Portable.cmake) and [MLX tests](../../../cmake/tests/Mlx.cmake) | Register the cases below in the actual CMake includes. Add portable sources in `cmake/PortableTargets.cmake` and Apple sources in `cmake/MlxTargets.cmake`. |

### Test loop

Run from the implementation worktree. Select the native preset. Use the main checkout's locked interpreter on macOS. Configure a clean build with MLX enabled for the Mac evidence.

```sh
preset=linux-arm64-debug
if [ "$(uname -s)" = Darwin ]; then
  preset=macos-arm64-debug
  root=$(git worktree list --porcelain | sed -n '1s/^worktree //p')
  cmake --preset "$preset" -DEDGELLM_MLX=ON -DPython3_EXECUTABLE="$root/.venv/bin/python"
else
  cmake --preset "$preset"
fi
check_cases() {
  cmake --build --preset "$preset" &&
    ctest --preset "$preset" --no-tests=error --output-on-failure -R "$1"
}
check_cases '^T-M2-0[123][.]'
```

Expect 17 portable cases plus `T-M2-02.mlx_registration` and `T-M2-03.mlx_fence` on Mac (confirm names with `ctest --preset "$preset" -N`). Use release-active `CHECK`, barriers and bounded waits. A missing test, compile error or skipped backend cannot be the red test.

## Task 1 — Reserve bytes and logical slots in one owner operation

**Files** Create `src/state/ledger.{hpp,cpp}`, `tests/unit/budget_governor.cpp` and `configs/test_profiles/memory.json`. Modify `src/state/local_budget.hpp`, `cmake/PortableTargets.cmake` and `cmake/tests/Portable.cmake`.

**Interfaces** Share the existing `MemoryEstimate` definition in `src/state/memory_estimate.hpp`. Add `Ledger::create(Limits) -> Result<std::unique_ptr<Ledger>>`, `try_reserve(MemoryEstimate) -> Result<Reservation>`, `Reservation::amend(MemoryEstimate) -> Result<void>` and `Ledger::snapshot() const -> LedgerSnapshot`. Use a bounded table of generation-tagged grants. A move transfers the sole right to settle a grant. Define limits for bytes, slots and grant/record counts. Validate them before allocating the tables. Snapshot equality below compares accounting fields, excluding diagnostic rejection counters.

- [ ] Register `T-M2-04.budget`. In `test_exact_cap`, start with 40 bytes of weights and a 20-byte old root, a pool of two slots with one occupied, and **another live grant** for 10 temporary bytes. Seed residents through a fixture helper until Task 2 replaces it with real records. [M2.03's test](../../../tests/unit/execution_plan.cpp) combines 16 temporary bytes in one estimate and requests zero slots.

```cpp
// Independent trials against the same baseline. Keep the 10-byte grant alive.
const auto before = ledger.snapshot();
CHECK(before.resident == 60 && before.pending == 10 && before.slots == 1);
CHECK(!ledger.try_reserve({21, 6, 1, 4}));
CHECK(!ledger.try_reserve({20, 6, 2, 4}));
CHECK(ledger.snapshot() == before);
auto grant = ledger.try_reserve({20, 6, 1, 4});
CHECK(grant && ledger.snapshot().total == 100);
CHECK(ledger.snapshot().resident == 60 && ledger.snapshot().slots == 2);
```

- [ ] Run `check_cases '^T-M2-04[.]budget$'` against a compiling implementation that omits prior pending bytes. The 101-byte request must expose over-admission. Repeat with the old root omitted. Remove both negative controls after recording the failures.
- [ ] Implement the predicate using `src/model/checked_arith.hpp`. Sum unique resident, all unconverted grant balances and the new resident, temporary and margin terms. Independently check occupied plus held plus requested slots. Preflight all counters and table capacity before publishing either delta. Reject overflow or exhaustion with `resource_exhausted`, including at `UINT64_MAX`. Never saturate or clamp a subtraction.
- [ ] In `test_competing_grants`, have two producers synchronize and enqueue identical 30-byte requests to one owner. Hold both results until inspected. Require `CHECK(accepted == 1 && peak == 100)` in both service orders, then retry after release. In `test_amend`, replace only the caller's outstanding balance. Verify 29→30 succeeds, 30→31 fails unchanged, and shrinking restores headroom. Cover add, multiply, slot and generation overflow, zero-byte slots, table exhaustion, move and double rollback. Only a never-transferred grant can auto-rollback.
- [ ] Rerun the budget filter and `check_cases '^T-M1-02[.]budget$|^T-M2-03[.]plan$'`. Require green and the original baseline after every failed or abandoned attempt. Commit `feat: [M2.04] reserve incremental peaks and slots atomically`.

## Task 2 — Reconcile unique storage and retire it with proof

**Files** Create `src/state/allocator.{hpp,cpp}` and `tests/unit/allocation_ledger.cpp`. Modify the ledger, budget fixture and portable CMake files from Task 1.

**Interfaces** Define `AllocationId{domain, arena, index, generation}`, `AllocationFact{id, class, capacity_bytes}`, move-only `ChargeSet` and validated `ReleaseProof`. Add `Ledger::prepare(Reservation&, std::span<const AllocationFact>) -> Result<PreparedCharges>`, `PreparedCharges::publish() noexcept -> ChargeSet`, `Ledger::retire(ChargeSet&&) noexcept` and `Ledger::reclaim(ReleaseProof) -> Result<void>`. Preallocate retirement and publication records from the ledger limits.

- [ ] Register `T-M2-04.identity`. Run `check_cases '^T-M2-04[.]identity$'` with one charge per view. `test_alias` must fail `CHECK(two_views.resident == one_view.resident)`. Cover shared arena occupancy, mapped slices, identical indices on different devices, contradictory sizes, generation reuse and a delayed duplicate release.
- [ ] Key by backing storage, never by pointer, view, request or subtotal. Track W weights, K KV, X execution/graph/readback, H host metadata/queues and A retained allocator capacity. Record refs, in-flight leases, capacity and retirement separately. A class change such as K→A moves the same charge. Bound graph cache bytes and entries independently, with leased victims ineligible and both limits zero while disabled.
- [ ] Validate the whole report, aliases, slot disposition and grant components before publication. Transfer materialized bytes from pending to resident exactly once. Settle unused balances only when their work is resolved. Hold transferred pool slots until logical release and return temporary slots on settlement. Abort retires any surviving allocations. Reclaim requires zero refs and leases, fence or proven no work, and matching physical release or verified context destruction. Never infer reclaim from a client terminal or an absent report.
- [ ] Pin `test_dense_overlap` to this timeline. The 10-byte grant is independent throughout. Retiring is a subset of resident. Here the staging allocation is released at settlement and the replacement occupies the second slot.

| Observation | Resident | Pending | Retiring | Total |
|---|---:|---:|---:|---:|
| Before replacement | 60 | 10 | 0 | 70 |
| Reserved | 60 | 40 | 0 | 100 |
| 20 materialized, staging and margin held | 80 | 20 | 0 | 100 |
| Published, old root awaiting close | 80 | 10 | 20 | 90 |
| Old storage physically released | 60 | 10 | 0 | 70 |

- [ ] Test actual 18 against approved 20, abort after partial allocation, delayed scratch release, cache retention and reuse, byte/count cache limits and a failed final record in a multi-record report. Assert no partial publication. Rerun `check_cases '^T-M2-04[.](budget|identity)$'` using real records for both tests. Commit `feat: [M2.04] reconcile physical allocations through reclaim`.

## Task 3 — Report allocations across the backend boundary

**Files** Modify `include/edgellm/backend/abi.h`, `src/execution/{registry,capabilities}.cpp`, `backends/{mock,cpu_ref,mlx}/registration.cpp`, `tests/conformance/{abi_c11.c,registry.cpp,capabilities.cpp}`, both test CMake includes, `tests/conformance/mlx_registration.cpp`, `cmake/PortableTargets.cmake`, the RFC and ADRs 0004/0005. Create `backends/common/memory_report.hpp`, `src/execution/memory_report.{hpp,cpp}` and `tests/conformance/memory_report.cpp`. Add the implementation to the portable target.

**Interfaces** Proposed draft extension for review with the backend owner. Add `ELLM_FEATURE_MEMORY_REPORT = 1u << 10` and a sized, tagged `ellm_memory_report_desc` whose first member is `ellm_telemetry_desc`. Reuse the telemetry slot. Add `MemoryReport::from(const ellm_memory_report_desc&) -> Result<MemoryReport>` to copy and validate facts into bounded owned storage. Keep the original telemetry operation available.

- [ ] Register `T-M2-04.report`. Run `check_cases '^T-M2-04[.]report$'` with only aggregate counters. `test_equal_size_replacement` must fail `CHECK(old.id != replacement.id && old.capacity_bytes == replacement.capacity_bytes)`. An unchanged aggregate cannot prove which root died.
- [ ] Specify three queries in the ADR and C header. `quote_load` accepts the sized model source on an open device and returns an `ellm_memory_estimate` before materialization. `changes` copies ordered allocation, alias, retain, retire and physical-release records since an acknowledged serial. `sample` returns observation values with availability flags. Include device lifetime, subject handle, step or load serial, backing ID, generation, class and byte capacity. Preserve changes across failed calls and after handle close until acknowledged. Preflight record capacity before work, refuse truncation and fail closed on gaps.
- [ ] Validate sizes, tags, reserved fields, pointer/count pairs, owner, monotonic serial and generation before adopting facts. Test short buffers with canaries, stale/malformed records, replayed batches, mismatched profile/table bits and an unextended backend. Require the bit for governed execution before load, preserving legacy registration and plain telemetry. Assert C11 sizes/offsets of existing records and the 136-byte required API prefix. Document feature support per built-in in ADR 0005 and the [RFC](../../design/draft/02-detailed-architecture.md).
- [ ] Instrument allocating and releasing paths in each built-in. Check every byte product, alignment and range, including full replacement KV, simultaneous scratch, graph buffers and output readback. Track backing capacity and actual lifetimes inside the backend. Preserve identity across views. Give mock an independent live-allocation table and bounded high-water counters. Include a failure after the first successful allocation and return the remaining identities. For opaque MLX internals use a conservative, documented reserved envelope and identify modeled terms separately. Never fabricate per-buffer facts from aggregate counters.
- [ ] Run `check_cases '^T-M2-02[.]|^T-M2-04[.]report$'` on portable and Apple builds. Exercise real MLX reports in `tests/conformance/mlx_registration.cpp`. Require bounded writes, accurate surviving allocations and unchanged legacy layout tests. Commit `feat: [M2.04] report scoped allocation and release facts`.

## Task 4 — Admit host storage and model load before allocation

**Files** Modify `include/edgellm/backend/registry.hpp`, `src/execution/{capabilities.cpp,device_worker.hpp,device_worker.cpp}`, `src/runtime/{engine.cpp,engine_internal.hpp}`, `backends/mlx/model/weights.cpp`, `tests/integration/engine_transaction.cpp` and `cmake/tests/Portable.cmake`. Add `tests/integration/memory_load.cpp`.

**Interfaces** Factor `BackendRegistry::open` into `open_device(std::string_view) -> Result<ProbedDevice>` and `ProbedDevice::load(const ModelSource&, std::span<const ProfileRequest>) && -> Result<BackendSession>` while keeping the old convenience call. Add a worker startup handshake returning the load quote followed by an owner grant or rejection. Add `EngineAccess::ledger_snapshot(const Engine&) -> LedgerSnapshot` for coherent, read-only diagnostics.

- [ ] Register `T-M2-04.load`. In `test_load_boundary`, define B from an independently calculated host allowance + fixture weights + simultaneous staging + margin. Run `check_cases '^T-M2-04[.]load$'`. Today's `DeviceWorker::loop` calls registry open before `start_backend` constructs a budget. At B−1 expose this with `CHECK(!opened && weight_load_calls == 0)`. At B require successful load and release of the temporary balance.
- [ ] Size host storage from validated `EngineLimits` and query limits using checked capacities. Cover bounded queues, mailboxes, retained history, ledger/report tables, control blocks and immutable plan storage including positions and tokens. Reserve before constructing the pools. Keep the existing query allowance (`query_limit * sizeof(TokenId) + 256`) only where it covers the actual buffers. Charge each simultaneous copy once. Track host baseline independently of the backend quote.
- [ ] Construct the ledger on the bootstrap owner before opening the worker. Prepay bounded probe and metadata parsing space. Let the worker probe, quote and wait without holding a shared lock. Approve load on the bootstrap owner before reading weight payloads. Revalidate the quoted source and sizes, enforce applicable device ceilings separately, and reject growth before materialization. Use the MLX loader's shard budget only as a sublimit of the approved grant. Transfer ledger mutation to the event loop once startup succeeds.
- [ ] Reconcile validated weight records and free only proven staging on success. Exercise partial shard failure, failed model negotiation after load, refused close, timeout and retry. Preserve the ledger through final model/device release on the worker, including failed startup. Require `CHECK(unreleased == surviving_capacity)` at each failure and zero live grants/records after complete shutdown. During this intermediate commit, limit the existing step budget to the checked remainder after the static startup charges. Remove that temporary partition in Task 5 and run both paths on the same ledger. Rebase M2.03 host-only expectations on independently computed H and W, retaining exact deltas for each step.
- [ ] Rerun `check_cases '^T-M2-04[.]load$|^T-M2-03[.](engine|quarantine|mlx_fence)$'`. Require mock and CPU fixture parity plus native startup on Mac. Commit `feat: [M2.04] govern engine startup and model teardown`.

## Task 5 — Carry the grant through the dense transaction

**Files** Modify `src/execution/{reservation,device_worker}.{hpp,cpp}`, `src/runtime/{engine.cpp,engine_internal.hpp}`, `src/state/sequence_state.{hpp,cpp}`, `tests/unit/execution_plan.cpp`, `tests/integration/engine_transaction.cpp` and `cmake/tests/Portable.cmake`.

**Interfaces** Adapt `StepReservation::acquire(Ledger&, MemoryEstimate, WriterSlot&) -> Result<StepReservation>` to own a Task 1 grant. Carry Task 3 reports in worker replies. Read and validate the changes after prepare, before commit, on cleanup errors and after close. Check identity and grant bounds before proceeding to submit. Store Task 2 charge sets in request state, deferred closes and worker cleanup. Preserve `QuarantinedStep`, `AbandonPackage` and parked worker state with the ledger and writer alive longer than the grants.

- [ ] Register `T-M2-04.transaction` as a new mode of the existing barrier-driven engine fixture. Run `check_cases '^T-M2-04[.]transaction$'`. Inject an accepted 20-byte candidate that reports 21. Require `CHECK(!admission_open && emitted_delta == 0 && violations == 1)`. Record the true exposure, even over cap, separately from bounded approved reservations. An injected violation must never count as a successful bounded run.
- [ ] Acquire after `execute_stage` and before `post_advance`. Serialize through the logical owner. Reserve dense `slots=1` as a temporary private slot, distinct from retained pool occupancy and the writer lock. Keep the second estimate in `execute_advance`. On growth reject before candidate creation, reserve, prepare or submit as M2.03 requires. Any future retry must get an approved amendment or fresh grant. No automatic shape change.
- [ ] Validate reports against approved components and key, generation, epoch and worker serial before `PreparedPublication::publish`. Prepare charge transfer and cursor/root publication together. Install them without failure in one owner turn. In `route_close`, `retry_deferred_closes` and worker cleanup, retire displaced or discarded roots by identity. Keep unmapped residuals charged. A missing record, mismatched proof or unauthorized allocation stops admission, records the discrepancy and enters containment.
- [ ] Exercise every row below. Check before and after each barrier with the independent mock table. Verify exactly one terminal per accepted request and no emission after cancellation. Preserve existing M2.03 diagnostics for resident plus held growth and reserved scratch plus margin. Expose the disjoint resident and pending fields separately in the new snapshot.

| Injected outcome | Required accounting |
|---|---|
| Refused stage, failed claim, pre-submit cancel, failed prepare or explicit no-work submit | Abort staged metadata. Refund unused balances once and retain any pinned children until close. |
| Timeout or cancel after acceptance, then real fence | Keep old and private roots, peak, margin, leases and writer through proof. Discard the candidate without emission. |
| Success, fenced error or invalid state | Charge actual survivors. Retire the correct root and release scratch only after cleanup. Follow existing replay or terminal disposition. |
| Refused result, reservation or sequence close | No next claim or generation reuse until child-first cleanup succeeds. A fence alone cannot prove allocator release. |
| Lost event, foreign candidate, device loss or unproven transfer | Hold the whole unresolved grant and old state. Plain drain and timeout release nothing. Verified teardown settles once. Forced destruction parks ownership. |

- [ ] Rerun `check_cases '^T-M2-0[34][.]'`. Require all prior controls, including the second-estimate rejection, forced abandonment and quarantine after a token. Commit `feat: [M2.04] retain ledger ownership through fence and cleanup`.

## Task 6 — Stop and resume admission under pressure

**Files** Create `src/state/budget_governor.{hpp,cpp}`. Modify `src/runtime/{engine.cpp,engine_internal.hpp}`, `src/state/sequence_state.{hpp,cpp}`, `src/execution/device_worker.{hpp,cpp}`, `configs/test_profiles/memory.json`, `tests/unit/budget_governor.cpp`, `tests/integration/engine_transaction.cpp` and portable CMake registration.

**Interfaces** Add `BudgetGovernor::from(PressureLimits) -> Result<BudgetGovernor>`, `observe(PressureSample, std::span<const Victim>) -> PressureDecision` and `SequenceState::preempt(RequestTable&, RequestKey) -> Result<SequenceHandle>`. Use an owner-injected sample source and victim eligibility for deterministic tests. Keep the existing public request API. Configure validated high and low footprint bytes in the internal backend config separately from the tracked byte cap. Only explicitly designated low-priority sessions qualify. With no designation use the no-victim path.

- [ ] Register `T-M2-04.pressure` on the engine fixture and run pure governor vectors under `T-M2-04.budget`. Run `check_cases '^T-M2-04[.](budget|pressure)$'` against single-threshold admission. In `test_hysteresis` use synthetic footprint bytes with high 90 and low 70. Require `CHECK(states == expected)` for 89, 90, 89, 71, 70, 69 → open, paused, paused, paused, paused, open. Reject low ≥ high. Test warning or critical pressure below 70, missing recovery data and quarantine during recovery.
- [ ] Pause new admission on high footprint or OS warning/critical. Resume only on a fresh normal sample strictly below low, after unresolved safety blocks clear. Keep a hard-limit refusal independent so a single oversized request cannot deadlock the engine. Publish the pause flag at ingress, reject with typed backpressure before assigning an ID, and recheck races on the owner before allocation. Wake on pressure change or bounded sampling deadline, including while idle. Continue cancellation, deadlines, polling, cleanup and shutdown.
- [ ] On entry disable optional overlap/speculation and trim idle scratch, then evict unleased inactive cache if available. Reassess after each action. Record unavailable stages, actual reclaimed bytes and the no-victim reason. If still needed choose a fenced Runnable low-priority session with retained history and no pending close, ordered by priority then oldest eligible request. Never choose an in-flight, draining, terminal or quarantined session. Reject infeasible work explicitly without busy retry, context truncation or silent offload.
- [ ] Validate KV invalidation before `ActionKind::Preempt`. Preserve history, emitted frontier and RNG, reset committed KV for replay, detach the root and retire it through Task 5. On recovery explicitly visit `Phase::Preempted` before the Runnable-only scan in `run_turn_device`. Recheck cancellation/deadline, acquire fresh storage and reuse `launch_replay` and `SequenceState::begin_replay`. Keep the fatal-device-loss path closed.
- [ ] In `test_pressure_replay` interrupt after one token. Require `CHECK(tokens == uninterrupted && terminal_count == 1)`, unchanged history and emitted count through preemption, and no resumption before acknowledged close. Test cancellation while paused, no victim, deferred trim, a leased cache, repeated samples without progress and an idle wake. Rerun `check_cases '^T-M2-04[.](budget|pressure)$|^T-M2-01[.]|^T-M2-03[.]engine$'`. Commit `feat: [M2.04] pause admission and replay safe pressure victims`.

## Task 7 — Prove bounded cycles and measure the target Mac

**Files** Create `tests/integration/{memory_cycles,footprint}.cpp` and `backends/mlx/runtime/memory.{hpp,cpp}`. Modify `backends/mlx/registration.cpp`, `src/execution/device_worker.cpp`, `configs/test_profiles/memory.json`, `cmake/{MlxTargets,tests/Portable,tests/Mlx}.cmake` and `.github/workflows/linux-arm64-ci.yml`.

**Interfaces** Implement Apple-private `sample_memory() -> Result<MemorySample>` behind Task 3's sample query. Feed OS pressure and footprint into Task 6. Emit timestamped observations and owner decisions joined by cycle, phase and command serial. Use `EDGELLM_M2_04_RAW_DIR` as an optional test output directory. Keep ordinary tests self-contained.

- [ ] Register portable `T-M2-04.cycles` and Apple-only `T-M2-04.footprint`, linked like `T-M2-03.mlx_fence`. Run `check_cases '^T-M2-04[.](cycles|footprint)$'`. Prove sensitivity by retaining one mock allocation per cycle and by removing a required sample column in the Mac fixture. Require failures at the first unbalanced drain and missing observation respectively.
- [ ] For 100 fixed mock cycles, execute load → prefill → replacement → decode → cancel or finish → drain → unload. Alternate success, prepare failure, proven rejection and delayed fence on a fixed schedule. Compare independent live capacities and peak to the ledger after every transition. Require `CHECK(peak <= cap && held_slots <= slot_limit)`. With cache disabled require exact baseline after every drain and zero after full teardown. With a fixed retained pool require constant post-warm-up live bytes, handles and record counts, then zero on explicit reclaim. Report high-water marks and the first mismatch.
- [ ] Reuse the [M0.02 probe](../../../spikes/mlx/memory.cpp) and [ADR 0002 observations](../../adr/0002-mlx-api.md). Sample a dedicated tiny dense MLX process at idle, load, fenced prefill/decode, release, warm reuse, trim and unload. Run two warm-ups and ten identical measured cycles. Synchronize before reading completed phases. Capture the following **separate** columns with units, provenance, timestamps and availability.

| Source | Measurements |
|---|---|
| Owner | W/K/X/H/A, pending resident, scratch and margin balances, retiring subset, slots, peak, limits and pressure action |
| MLX | Active, cache and peak bytes. Record peak reset boundaries and cache policy |
| Native Metal | Live separately owned resource capacities from the backend registry. Report a verified zero when there are no separate resources |
| macOS | Mach `TASK_VM_INFO.phys_footprint`, OS pressure level from memory-pressure notifications with an initial sample, system swap used via `vm.swapusage`, physical RAM, OS and SDK |

- [ ] Compare like phases across cycles. Report minima, maxima, first-to-last deltas and the post-unload series at 0, 1 and 5 seconds. Require stable tracked live allocations after warm-up with no unexplained accumulation. Investigate cache and process trends separately. Explain gaps such as allocator retention or delayed footprint decay. Never sum UMA observations or claim the OS obeys the ledger cap. Exercise admission on the Mac with a deliberately low configured footprint threshold, keeping simulated pressure separately labeled. A missing reading stays unavailable, never zero.
- [ ] Extend Linux ARM64 CI using the M2.03 exact-inventory check. Require exactly `budget`, `identity`, `report`, `load`, `transaction`, `pressure`, `cycles` under `T-M2-04.` in debug, release, ASan/UBSan and TSan. Fail missing, extra, skipped or failed tests. Mac requires those seven plus `footprint`. Run the complete filter below and commit `test: [M2.04] qualify bounded cycles and capture Mac memory series`.

## Task 8 — Qualify the implementation and preserve evidence

**Files** Create `artifacts/M2/M2.04/{README.md,gate.json,gate-inputs.json,accounting.json,pressure.json,footprint.json,capacity.json}`. Update [M2.04 and its handoff](../../implementation/detailed/M2-engine-memory.md#m204--budget-governor-and-reservation-ledger) after review.

**Interfaces** Use the [gate catalog](../../../configs/gates/v0.1.json) and [M2.03 evidence structure](../../../artifacts/M2/M2.03/gate.json). The catalog requires the Mac target for M2.04 across profiles. Portable results establish the mock/CPU invariants independently.

- [ ] On one fixed code revision run the following on each native host. Start with a fresh output directory per preset. Keep raw red controls from each task with their revisions. Record CI run ID and tested SHA separately from local results.

```sh
set -eu
[ "$(uname -m)" = arm64 ] || [ "$(uname -m)" = aarch64 ] || exit 1
case "$(uname -s)" in
  Darwin) set -- macos-arm64-debug macos-arm64-release
          root=$(git worktree list --porcelain | sed -n '1s/^worktree //p')
          py="$root/.venv/bin/python" ;;
  Linux)  set -- linux-arm64-debug linux-arm64-release linux-arm64-asan linux-arm64-tsan
          py=python3 ;;
  *) exit 1 ;;
esac
"$py" tools/gates/validate.py catalog
for preset in "$@"; do
  export EDGELLM_M2_04_RAW_DIR="$PWD/artifacts/M2/M2.04/raw/$preset"
  mkdir -p "$EDGELLM_M2_04_RAW_DIR"
  case "$preset" in
    macos-*) cmake --preset "$preset" -DEDGELLM_MLX=ON -DPython3_EXECUTABLE="$py" ;;
    linux-*) cmake --preset "$preset" -DEDGELLM_MLX=OFF ;;
  esac
  cmake --build --preset "$preset"
  ctest --preset "$preset" -N -R '^T-M2-04[.]' > "$EDGELLM_M2_04_RAW_DIR/inventory.txt"
  ctest --preset "$preset" --no-tests=error --output-on-failure \
    -R '^T-M2-04[.]' --output-log "$EDGELLM_M2_04_RAW_DIR/acceptance.log"
  ctest --preset "$preset" --no-tests=error --output-on-failure \
    -R '^T-M2-0[123][.]|^T-M1-02[.]budget$' --output-log "$EDGELLM_M2_04_RAW_DIR/regression.log"
done
```

- [ ] Require the Task 7 inventories, all predecessor controls, zero sanitizer findings and no skipped required cases. Check the reporting path by withholding a Mac series from a scratch copy. Its row must become `NOT_RUN` and the package cannot pass. A measured invariant failure is `FAIL`. Reserve `N/A` for excluded optional capabilities with a reason.
- [ ] Summarize the boundary timeline, competing grants, failures and reclaim proofs in `accounting.json`, policy inputs and ordered actions in `pressure.json`, and per-phase Mac observations and explanations in `footprint.json`. Draft M7 rows in `capacity.json` keyed by model lock, KV format, context, active requests and physical RAM. Separate persistent weights, KV, scratch peak, retired bytes and process footprint. Mark unmeasured combinations `NOT_RUN`. Tiny results do not qualify installed Qwen models.
- [ ] Commit the sanitized raw snapshot first. Record its full commit, each file's SHA-256, commands, UTC times, revision, dependency and fixture locks, profile digest, seeds, sample counts, device and toolchain in `gate-inputs.json`. Verify retrieval with `git show "$snapshot:artifacts/M2/M2.04/raw/$preset/acceptance.log"` and compare its digest. Preserve the snapshot in reachable history when merging. Prune only the summarized raw files in a later commit.
- [ ] Record each check's `id`, `required_for`, target, backend, profile, status, evidence paths and reason in `gate.json`. Explain deviations, reproductions and review state in the README. Confirm every retained path resolves, the raw digests match and `git diff --cached --check` passes. Commit `test: [M2.04] record reservation and pressure qualification`. Keep #21 open until the required evidence and implementation have been reviewed. Leave the milestone rollup to M2 exit.
