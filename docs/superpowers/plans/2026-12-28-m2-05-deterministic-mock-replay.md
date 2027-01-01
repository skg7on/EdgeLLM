# M2.05 Deterministic mock replay and lifecycle qualification implementation plan

> **For agentic workers** Use `superpowers:subagent-driven-development` or `superpowers:executing-plans` to implement this plan task by task. Track each step with its checkbox.

**Goal** Prove [issue #22](https://github.com/skg7on/EdgeLLM/issues/22) with at least 100,000 seeded operations per qualification run, identical independent replays, a detected illegal reclaim and clean native ARM64 sanitizer runs.

**Architecture** Drive the existing engine, ledger and dense mock through a virtual event queue. An independent checker consumes observed owner decisions and backend lifetimes as they happen. Exercise the same owner and worker without deterministic scheduling in a separate concurrent stress test.

**Tech stack** C++20, draft backend ABI 1.1, CMake/CTest, vendored JSON, repository SHA-256, native Apple silicon and Linux ARM64 CPU reference and mock.

**Spec** [Detailed M2.05](../../implementation/detailed/M2-engine-memory.md#m205--mock-backend-deterministic-trace-and-property-tests) · [Fault coverage](../../implementation/high-level/M2-engine-memory.md) · [RFC §14](../../design/draft/02-detailed-architecture.md#14-rfc-02-implementation-contracts-normative-design) · [Execution guide](../../implementation/high-level/00-execution-guide.md) · [Gate catalog](../../../configs/gates/v0.1.json)

## Global constraints

- Validation owns M2.05. Require M2.01–04 for acceptance on both `apple-m5` and `linux-arm64` across all catalog profiles. Keep M2.06 installation and CLI work, M3 batching and performance claims outside this package.
- Follow [ADR 0004](../../adr/0004-execution-ownership.md) and [ADR 0005](../../adr/0005-memory-and-capabilities.md). Preserve one logical owner, one device worker, one prepared plan and one command in flight. Only the worker calls the backend. Never block while holding an ingress, control, ledger or mailbox lock.
- Keep the ordinary mock behavior, public engine, ABI layouts and capabilities stable. Default all controls off. No Python or accelerator dependencies in the portable runtime. Apply [repository rules](../../../.claude/rules/) including checked factories, typed `Result<T>`, RAII and license headers.
- Omit prompts, token IDs, raw namespace keys, pointers and process-global IDs from traces and diagnostics. Only synthetic reproduction fixtures may contain private input values. Keep mock time separate from measured hardware time.
- Work in a fresh `.claude/worktrees/` checkout on `feat/m2-05-deterministic-replay`. Use release-active `CHECK` assertions. Save each intended red failure and its revision before fixing it. Stage only the listed files and run `git diff --cached --check` before each commit.

## Review focus

| Failure mode | Required observation | Task |
|---|---|---|
| A cancelled request publishes its terminal while the backend still owns KV | An early reclaim fails on the exact lease, even when totals balance at drain. | 1 |
| A deadline, arrival and fence share a tick | The original deadline suppresses publication in every run, regardless of host wake order. | 2, 4 |
| A late completion targets a recycled slot | The old generation cannot release or emit for the new request. | 3, 4 |
| Pressure interrupts decode after an output, then the same token value occurs again | Recovery preserves the output frontier. Only duplicate positions are illegal. | 1, 4 |
| Shutdown races a blocked poller and a stalled device | Every accepted request terminates once. The timed-out engine retains ownership through successful retry. | 6 |

---

## Starting point and dependency boundary

At `7171e9b` the recorded [M2.01](../../../artifacts/M2/M2.01/gate.json), [M2.02](../../../artifacts/M2/M2.02/gate.json) and [M2.03](../../../artifacts/M2/M2.03/gate.json) gates report `PASS`. [Issue #21](https://github.com/skg7on/EdgeLLM/issues/21) remains open. [PR #107](https://github.com/skg7on/EdgeLLM/pull/107) at `2559709` proposes the M2.04 ledger and pressure interfaces. Its names below are provisional.

| Existing code | Reuse or extend |
|---|---|
| [Queue replay](../../../tests/integration/engine_queues.cpp), [clock](../../../src/runtime/event_loop.hpp) | Reuse `ManualClock`. The four-request `StepSource` test covers the queue path. Route qualification through `EngineAccess::start_backend`. |
| [Mock registration](../../../backends/mock/registration.cpp), [event stream](../../../include/edgellm/backend/mock_events.hpp) | Preserve dense F32, vocabulary 260, context 64, private destinations and pending-first polling. Add bounded simulation to the existing handle owners. |
| [Engine](../../../src/runtime/engine.cpp), [worker](../../../src/execution/device_worker.cpp), [internal observations](../../../src/runtime/engine_internal.hpp) | Coordinate `run_turn_device`, `wait_worker` and `execute_advance`. Clock injection alone leaves real poll sleeps and a 2 ms reply wait in the ordering path. |
| [Transaction fixture](../../../tests/integration/engine_transaction.cpp), [trace checks](../../../tests/fault/completion_protocol.cpp) | Reuse identity, barrier and mutation patterns. Preserve the M2.03 trace reader and evidence unchanged. Give M2.05 a separate streaming schema. |
| [Portable targets](../../../cmake/PortableTargets.cmake), [test registration](../../../cmake/tests/Portable.cmake) | Register all new cases in the existing CMake includes. There is no `tests/CMakeLists.txt` at this revision. |

On 2026-12-28 the portable macOS ARM64 debug build at `7171e9b` passed all 28 cases selected by `prior` below with MLX disabled, including 17 M2.01–03 tests. This baseline predates M2.04 and M2.05.

Tasks 1–2 can be developed as standalone fixtures. **Before Task 3**, rebase onto the M2.04 implementation and reconcile the names and units of `LedgerSnapshot`, allocation change reports, pressure injection and victim selection. Run `T-M2-04` and inspect its gate. Require coherent resident/pending/slot snapshots, physical release acknowledgements and a real fenced preempt/resume path. If missing, record the dependency gap against #21. A local arithmetic model cannot qualify the engine ledger.

### Test loop

Run from the implementation worktree. Choose the native debug preset, then use `check_m205` after every edit. A compile failure, zero selected tests, skip or watchdog expiry cannot satisfy a specified red assertion.

```sh
configure_m205() {
  case "$1" in
    macos-arm64-*)
      repo=$(git worktree list --porcelain | sed -n '1s/^worktree //p')
      cmake --preset "$1" -DPython3_EXECUTABLE="$repo/.venv/bin/python" "$2" ;;
    linux-arm64-*) cmake --preset "$1" -DEDGELLM_MLX=OFF ;;
    *) return 2 ;;
  esac
}
check_m205() {
  cmake --build --preset "$1" &&
    ctest --preset "$1" --no-tests=error --output-on-failure -R "$2"
}
case "$(uname -s)" in
  Darwin) preset=macos-arm64-debug ;;
  Linux) preset=linux-arm64-debug ;;
esac
prior='^T-(M0-06[.]|M0-03[.]oracle_.*contract|M1-02[.]|M1-05[.]cursor|M1-06[.]sampler|M2-0[1-4][.])'
focused='^T-M2-05[.]'
configure_m205 "$preset" -DEDGELLM_MLX=OFF && check_m205 "$preset" "$prior"
```

## Task 1 — Detect an illegal reclaim before building the generator

**Files** Create `tests/property/lifecycle.cpp` and `tools/trace_replay/{transition.hpp,invariants.hpp,invariants.cpp}`. Modify `cmake/tests/Portable.cmake`.

**Interfaces** Add a test-only static library `edgellm_replay` linked to `edgellm_builtins_portable` and a driver `edgellm_m2_properties` with a mode per case. Define `Transition` as an ordered observation, `Violation{code,seq,request,command,allocation}` and `Checker::observe(const Transition&) -> std::optional<Violation>`. `Checker::finish() const -> std::optional<Violation>` checks obligations at full drain. Keep the first failure sticky.

- [ ] Register `T-M2-05.invariants` with labels `property;fault`. In `test_illegal_reclaim` construct the ordered witness below. Use one admitted request, generation 3, epoch 7, allocation A and a 100-byte cap. Begin with zero holdings. Give the checker a compilable initial implementation that accepts every row.

| Sequence | Valid witness | Mutation |
|---|---|---|
| 1–3 | Admit, reserve 20 bytes and one slot, then accept submit with a lease on A | Same |
| 4–5 | Cancel and publish one client terminal, keeping the grant | Same |
| 6 | Observe fence | Reclaim A immediately |
| 7–9 | Discard, confirm physical close and settle the grant | Stop at the first violation |

```cpp
CHECK(!valid_failure);
CHECK(bad && bad->code == Code::reclaim_while_leased);
CHECK(bad && bad->seq == 6 && bad->allocation == a);
```

- [ ] Run `check_m205 "$preset" '^T-M2-05[.]invariants$'`. Capture the failed `reclaim_while_leased` check. Inject the mutation into a copied observation stream only. Never free live storage to demonstrate the defect.
- [ ] Track request lifetime by run-local admission ordinal plus slot/generation, command by that lifetime plus epoch and submission serial, backing by device lifetime plus allocation identity/generation. Derive outstanding obligations from observed acquire, transfer, proof, decision and close operations. Check each row before accepting the next. Distinguish proven no-work rollback, matching fence and verified context destruction. Pending, timeout, plain drain and terminal publication confer no release right. Refused closes retain charges and prevent reuse. Require one settlement per grant.
- [ ] Add `test_mutations` with one corruption per valid copy. Assert `CHECK(first.code == expected && first.seq == changed_seq)` for repeated terminal in another epoch, duplicate emitted position, emission after terminal, cursor gap, wrong proof identity, charge dropped on refused close, duplicate free, cap 101/100, slot exhaustion and checked-add overflow. At finish reject an accepted request with no terminal and a surviving handle. Permit two equal token values at distinct positions, queued delivery after an earlier publication and reuse after safe generation advance.
- [ ] Rerun the same filter and `^T-M2-03[.]trace$`. Require both green and a positive count of detected mutations. Commit `test: [M2.05] detect premature reclaim and lifecycle violations`.

## Task 2 — Make time, cost and event ordering reproducible

**Files** Create `backends/mock/{clock,executor,faults}.{hpp,cpp}`, `tools/trace_replay/profile.{hpp,cpp}` and `configs/test_profiles/lifecycle.json`. Extend `tests/property/lifecycle.cpp`, `cmake/PortableTargets.cmake` and `cmake/tests/Portable.cmake`.

**Interfaces** Compile the mock sources into `edgellm_mock` with private headers. Give `edgellm_replay` private access to those headers and `edgellm_use_json`. Add `Profile::from(const Json&) -> Result<Profile>`, `EventQueue::push(Tick, Action) -> Result<void>`, `EventQueue::pop() -> std::optional<ScheduledAction>`, `cost_ns(Costs, Shape) -> Result<std::uint64_t>` and `FaultScript::take(CommandKey, Phase) -> std::optional<Fault>`. Use a typed action variant and integer nanoseconds relative to a fixed origin.

- [ ] Register `T-M2-05.clock`. In `test_tied_events` insert equal-time events in reverse class order with two arrivals. Assert `CHECK(order == expected_order && arrival_ids == original_order)`. Run `check_m205 "$preset" '^T-M2-05[.]clock$'` against insertion order alone. Expect the class order to fail.
- [ ] Order by `(time_ns, class_rank, insertion_serial)`. At a tick process shutdown, cancel/detach, deadline, pressure, device readiness, arrival, then reader poll. Preserve insertion order within each class. Select the earliest pending arrival, deadline, control or device event. Add deadlines only for accepted live requests. Reject past times, serial wrap, unrepresentable deadlines and same-tick insertion behind an already processed class. Consume expired stale timers without touching a reused slot.
- [ ] Pin proposed profile v1 defaults in JSON. Use four request slots, ingress count 3, ingress bytes 128, one mailbox token, context 64, maximum prompt 16 tokens (64 bytes), maximum new tokens 8, query limit 2, vocabulary 260 and greedy sampling. Compute `base + per_query*q + per_context*prior_kv + per_item*batch` with coefficients `100, 20, 3, 5` ns. Require `CHECK(cost_ns_2_4_1 == 157)`. Only batch 1 is executable. Preserve the mock's greedy `(last_input + 1) % 260` and test 259 → 0. Tokens must stay identical across chunking and replay.
- [ ] In `test_invalid_script` reject overflowing products, time plus latency overflow, zero query, context overflow, ambiguous phase matches, exhausted pending-only scripts and unknown profile fields. Key fault rules by stable scenario request, step ordinal and phase. Consume each once on the matching command and report unconsumed mandatory rules. Preserve `MockEventStream` storage through event release and repeat its terminal result on repoll without applying it twice.
- [ ] Rerun `check_m205 "$preset" '^T-(M2-05[.]clock|M0-06[.]mock_events|M2-02[.]mock)$'`. Commit `feat: [M2.05] schedule virtual mock events with checked costs`.

## Task 3 — Bound the actual mock and script transaction failures

**Files** Create `backends/mock/memory.{hpp,cpp}` and `tests/fault/mock_lifecycle.cpp`. Extend `backends/mock/{registration.cpp,executor.hpp,executor.cpp,faults.hpp,faults.cpp}`, both CMake includes from Task 2 and the lifecycle profile. Read the merged M2.04 memory report and ledger contracts first.

**Interfaces** Add `Simulation::from(SimulationLimits, FaultScript) -> Result<std::shared_ptr<Simulation>>`, `Simulation::snapshot() const -> DeviceSnapshot` and `PhysicalBudget::acquire(BackingId, std::uint64_t) -> Result<void>`. Reuse M2.04's mock allocation table as the physical source of truth. The core remains responsible for admission. Expose an internal scoped worker binding for the next mock open, consumed once by `open_device_thunk` into its `DeviceState`. Keep observations alive through device close using the external simulation owner.

- [ ] Register `T-M2-05.faults`. In `test_replacement_peak` independently sum live backing capacity, full replacement and simultaneous temporary bytes. For the current shape the KV term is `256*(prior_kv+q)` and scratch plus logits is `128*q+1040` bytes. Include any additional M2.04 charged device terms exactly once. With ample application budget force a device-local cap B−1 directly at the mock boundary. Require `CHECK(!allocated && peak <= limit && old_root_live)`. Run `check_m205 "$preset" '^T-M2-05[.]faults$'` before enforcing the cap and observe the excess allocation.
- [ ] Enforce checked capacity before physical growth, including partial failures. At B accept exactly, at B−1 return `resource_exhausted` and preserve all surviving identities. Charge aliases once. Count old, candidate, scratch and retained allocations until their own confirmed physical releases. Test a refused release followed by a successful retry. Pin application and device limits separately in the profile from the merged load and host budgets. Record their resolved byte values and slot limits. In Task 4, also verify that the owner refuses an oversized estimate before any step allocation.
- [ ] Bind simulation only on the worker that opens the instrumented mock. Clear the scoped binding on failed opens. Leave ordinary mock, CPU and MLX opens untouched. Test two simultaneous sessions with distinct scripts and caps. Require `CHECK(a.fault_hits == 1 && b.fault_hits == 0)`. Exercise these fault families through the real dispatch table.

| Injection | Assertion at the boundary |
|---|---|
| OOM, failed prepare, explicit no-work submit | No unpublished candidate escapes. Refund only after child cleanup. |
| Delayed readiness, repeated poll timeout, cancellation | No result or proof until the scheduled fence. Retain grant and writer. |
| Fenced partial write or bad processed count, generation or epoch | Suppress publication and resolve against the original lease. Only an authorized recoverable invalidation may replay. |
| Resolved duplicate delivered while a successor is active | The old command cannot settle the new one. Unknown live identity fails closed. |
| Accepted submit with lost event, device loss, failed teardown | Stop admission and retain all owners until verified destruction. Never restart a partially streamed fatal request. |
| Refused child close | No parent close, refund or generation reuse before acknowledgement. |

- [ ] Reorder saved notifications relative to later arrivals, controls and a newer live command. Feed a delayed copy of a resolved completion through the actual completion identity check. Never invent a second outstanding device command or read an already released result. In `test_stale_after_reuse` assert `CHECK(successor_before == successor_after && successor_leases == 1)`. Verify one terminal per accepted request once integrated in Task 4.
- [ ] Run `check_m205 "$preset" '^T-M2-(02[.]mock|03[.]|04[.]|05[.]faults)'`. Require each script to hit its intended phase. Commit `feat: [M2.05] enforce finite mock capacity and scripted failures`.

## Task 4 — Drive the engine and compare independent transition streams

**Files** Create `tools/trace_replay/{runner,trace}.{hpp,cpp}`, `tools/trace_replay/schema.json` and `src/runtime/replay_control.hpp`. Modify `src/runtime/{engine_internal.hpp,engine.cpp}`, `src/execution/device_worker.{hpp,cpp}`, `tests/property/lifecycle.cpp`, `tools/trace_replay/invariants.cpp` and `cmake/tests/Portable.cmake`.

**Interfaces** Add an optional per-engine `ReplayControl` to the private backend configuration. Let its worker-start hook install the Task 3 binding before registry open on the device thread. The replay library implements this hook so the core never links to mock symbols. Provide `checkpoint(Phase, CommandKey) noexcept` and `observe(const Observation&) noexcept` for bounded handoff and immutable snapshots. Implement `run(const Profile&, std::span<const ScheduledAction>, TraceSink&) -> Result<RunSummary>`. The driver owns the queue, clock and sink. The core sees only the internal interface.

- [ ] Register `T-M2-05.replay`. In `test_deadline_at_fence` schedule a deadline, cancellation of a different request, a fence and an arrival at one tick. With an initial ungated poll that completes before the clock advances, expose `CHECK(expired.emitted == 0 && expired.terminals == 1)`. Run `check_m205 "$preset" '^T-M2-05[.]replay$'`. Also corrupt a single equal-time row in run two and require the comparator to identify its exact sequence.
- [ ] Start a fresh registry, simulation, engine, ledger and `ManualClock` per run. Quiesce the owner before the next dispatch and park the worker at pending poll outside all locks. Advance the clock only while relevant participants are parked. Issue one ordered action, release the corresponding owner or worker permit and wait for its numbered acknowledgement. At a tied deadline run the owner's control sweep before releasing the fence. At idle wake the existing clock signal. In `wait_worker` allow ingress and controls to finish while the worker waits. Never require an idle owner while it awaits a worker reply.
- [ ] Replace real retry sleeps and poll backoff with permits only for controlled runs. Allow immediate owner/worker exchanges to settle to the next observable boundary before advancing time. Use predicate waits, a progress bound and a wall-clock watchdog only to fail a stuck test. On abort unblock both participants and drain safely. Capture facts into bounded buffers without calling test code under a lock. Assign sequence at the ordered handoff, never by sorting racing log lines. A dropped or overwritten observation fails the run.
- [ ] Specify strict versioned JSONL rows using the following field groups. Use `parse_bounded_json`, `canonical_json` and incremental `Sha256`. Require exact integer types, one LF per row, contiguous sequence, nondecreasing time and explicit nulls for inapplicable fields. Reject extra properties, malformed input, truncated final records and unknown versions. Derive opaque IDs by first ordered admission or acquisition. Preserve real slot generations, producing epochs and cursor ranges from event provenance.

| Group | Required data |
|---|---|
| Ordering | Schema version, sequence, virtual ns, originating action serial, event kind, phase, path and status |
| Identity | Session ordinal, request ordinal, slot, generation, epoch, command serial, opaque allocation and lease references |
| Progress | Before/after `{prompt_len,history_len,committed_kv,emitted}`, query/context lengths, batch, dtype, page count, predicted and actual virtual duration |
| Accounting | Signed resident, pending, retiring, slot and lease deltas, post-step balances, limits, physical live/peak bytes and handle counts by kind |
| Outcome | Submit proof, completion status and disposition, fence or teardown identity, owner decision, emitted position, terminal reason, physical release acknowledgement |

- [ ] Compare the checked sums with M2.04 snapshots after each mutation. Require `resident + pending <= cap` with margin included once and retiring a resident subset. Independently check slots, physical cap, actual allocation coverage and release order. Enforce `committed_kv <= history_len`, nondecreasing emitted count, one new position per publication and no publication after terminal. Distinguish logical terminal, delivery and device retirement. A detached reader still requires one logical terminal. A rejected submit creates no terminal obligation.
- [ ] In `test_pressure_frontier` use prompt length 5 and chunks 2/2/1. Check committed KV 2, 4, 5, first output `(5,6,5,1)`, fenced pressure preemption, confirmed close, then replay with retained history and RNG. Compare to uninterrupted output in memory. Require `CHECK(next_committed == 6 && next_emitted == 2)`. Exercise zero output, EOS, max length, mailbox overflow, repeated cancel, detach and every Task 3 fault. Mutate a real trace with Task 1's early reclaim and require the same violation.
- [ ] In `test_fresh_replay` perturb host scheduling and global request ID allocation between runs. Compare canonical rows byte for byte including order and count, reporting the first differing field. Check `CHECK(rows_equal && digest_a == digest_b && dropped == 0)`. Add `test_trace_privacy` with forbidden field names and synthetic canaries in input and error paths. Rerun `check_m205 "$preset" '^T-M2-0[1-5][.]'`. Commit `feat: [M2.05] replay engine transitions under virtual time`.

## Task 5 — Qualify 100,000 operations and shrink failures

**Files** Create `tools/trace_replay/{main.cpp,generator.hpp,generator.cpp,minimize.hpp,minimize.cpp}`. Extend `tools/trace_replay/schema.json`, `tests/property/lifecycle.cpp`, `configs/test_profiles/lifecycle.json` and `cmake/tests/Portable.cmake`.

**Interfaces** Add the uninstalled `edgellm_trace_replay` executable linked to `edgellm_replay`. Define `generate(const Profile&, std::uint64_t seed, std::size_t count) -> Result<Scenario>` and `minimize(const Scenario&, const FailureSignature&) -> Result<Reproducer>`. A scenario stores explicit timestamped actions with stable logical references. Extend `schema.json` with separate definitions for action input, reproduction fixture and public observation. Do not accept private fields in public rows. A reproducer pins the generator version, profile digest, seed, fault script, original prefix, minimized actions and expected failure.

- [ ] Register `T-M2-05.minimize` and `T-M2-05.qualification` with label `property`. In `test_minimal_repro` surround the Task 1 mutation with irrelevant actions, a later distinct fault and a trailing shutdown. Require `CHECK(reproduces && predecessor_passes && no_removable_action)`. Run `check_m205 "$preset" '^T-M2-05[.]minimize$'` against a reducer returning the entire input. Expect the removable-action check to fail.
- [ ] Use `std::mt19937_64` with explicit unsigned rejection sampling for bounded draws, fixed draw order and versioned golden vectors. Generate legal, bounded episodes with explicit controls, fault choices, pressure, deadlines and reader progress. Mix short successful requests, delayed cancellation, cancellation after first output, saturated queues, fenced preemption, recoverable failure, fatal containment with eventual teardown proof and stop during flight. Close each episode before starting a new engine. Bound active requests, queued actions and retries. Fail on a stalled episode with its last acknowledged action.
- [ ] Use fixed seeds `1801, 2003, 2004, 2005` with at least 25,000 executed actions **each** per preset. Finish the last episode. Count each distinct seeded input actually executed once, excluding generated trace rows, automatic drain, waiting, stale skips, negative controls, reductions and the second run. Report attempts, accepted, rejected and skipped separately. Require observed submit, reserve, preempt, complete, fail, reclaim, cancel and stop on real paths, plus nonzero delayed, reordered and stale fault hits. Add `test_short_campaign` with `CHECK(!qualifies(99999) && !missing_preempt_passes)`. Nightly adds one fresh recorded seed with at least 100,000 actions.
- [ ] Regenerate from each seed twice with independent process state. Compare input bytes and the full ordered transitions, streaming against a temporary file per episode. Keep only streaming digests and counters for passing episodes. Fail on any mismatch, missing coverage, incomplete action consumption, outstanding request, dropped trace or invariant failure. Log the seed before execution. Persist the current synthetic episode before running it so a sanitizer abort has a recovery path.
- [ ] Stop at the first bad observation. Save the original event prefix through that row and the input prefix needed to produce it. Replay with a cut at the observation boundary, without injecting an artificial end-of-input drain. Verify the preceding prefix is clean. For end-only violations preserve the explicit drain. Reproduce divergence with both runs. Identify the fault by invariant or differing field, phase and stable logical subject, independent of renumbered rows.
- [ ] Remove contiguous action blocks deterministically, then single actions until no legal deletion preserves the signature. Retain original timestamps and logical references. Reject dangling targets, malformed candidates, watchdogs and unrelated errors. Recheck the minimized input twice from fresh state. If a failure will not reproduce, retain the original and mark reduction incomplete. Keep the campaign failed. For process crashes perform reduction offline by rerunning the same instrumented executable.
- [ ] Provide these CLI modes. `qualify` runs the fixed set unless an additional `--nightly-seed` is supplied, in which case it also runs that seed. `replay` accepts an explicit fixture. `minimize` writes the reduced fixture after verification. Exit 0 for a clean run, 1 for an observed invariant violation or mismatch and 2 for invalid inputs or infrastructure failure. A successful reduction exits 0 only if replay of its output returns the original failure.

```sh
tool="build/$preset/edgellm_trace_replay"
profile=configs/test_profiles/lifecycle.json
out="build/$preset/m205"
"$tool" qualify --profile "$profile" --out "$out"
# After a failing run, use its saved episode.
"$tool" minimize --profile "$profile" --input "$out/failure.json" --out "$out/minimal.json"
"$tool" replay --profile "$profile" --input "$out/minimal.json"
```

- [ ] Run `check_m205 "$preset" '^T-M2-05[.](minimize|qualification)$'`. Require a working reduced mutation and at least 100,000 primary actions with zero violations on valid runs. Commit `test: [M2.05] qualify seeded histories and minimize failing prefixes`.

## Task 6 — Race concurrent clients against shutdown

**Files** Create `tests/integration/lifecycle_stress.cpp`. Modify `cmake/tests/Portable.cmake` and the lifecycle profile. Use the tiny CPU fixture from [built-in execution](../../../tests/conformance/builtin_execution.cpp) and the controlled delayed mock from Task 3.

**Interfaces** Register `T-M2-05.stress` with labels `integration;property;fault`. Reuse Task 4’s observation interface without permits. Implement `run_stress(const Profile&, BackendKind, std::uint64_t seed) -> Result<StressSummary>`. Disable replay permits and use the production scheduler. Keep the mock fence latch independent of the client threads.

- [ ] In `test_shutdown_while_leased` hold an accepted mock step, block a reader, then call `shutdown(0ms)`. Assert timeout, one retained lease and no premature sequence release. Establish sensitivity by dropping one release acknowledgement in the fixture's accounting and requiring `CHECK(live_handles_after_drain == 0)` to fail. Run `check_m205 "$preset" '^T-M2-05[.]stress$'`, save the red result and retain this mutation as an expected checker rejection.
- [ ] Start four producers, two exclusive reader queues, a canceller using copied IDs and one shutdown caller. Use barriers to guarantee accepted work before shutdown, a simultaneous submit race, a blocked poll, duplicate cancels, a slow consumer and a post-close submission. Move each handle to exactly one reader. Record accepted IDs under synchronization. Include a deliberate detach subset. Exercise 32 rounds per backend, rotating the initiator and overlap point. Allow typed backpressure and shutdown rejection. Require witnessed overlap and positive accepted counts for each backend.
- [ ] Release the mock fence, retry shutdown with a bounded wait and join all participants before destroying the engine. Check exactly one owner terminal per accepted request, one delivered terminal per attached reader, no repeated position, no post-terminal publication and no event for a rejected request. Treat poll timeout separately. Use synchronized snapshots and failure-safe latch release. Keep ordering assertions out of this genuinely concurrent run.
- [ ] In `test_complete_drain` check `EngineAccess::residency`, `diagnostics`, the M2.04 ledger and `final_backend_telemetry` at the appropriate boundaries. Require no queued credits, outstanding clients, leases, grants or child handles. Final telemetry is taken **before** session release. Count successful model/device closes independently via forwarding release observers on both backend tables. After join and destruction require `CHECK(handles_by_kind.empty() && live_bytes == 0 && double_releases == 0)`. A quarantine timeout is an intermediate result only.
- [ ] Run `check_m205 "$preset" '^T-M2-05[.]stress$'` and repeat on both Linux sanitizer presets in Task 7. Require every round to drain, no hung pollers and zero sanitizer diagnostics. Commit `test: [M2.05] stress concurrent CPU and mock shutdown`.

## Task 7 — Enforce native coverage and preserve reproducible evidence

**Files** Modify [Linux ARM64 CI](../../../.github/workflows/linux-arm64-ci.yml) and [the M2.05 work package](../../implementation/detailed/M2-engine-memory.md#m205--mock-backend-deterministic-trace-and-property-tests). Create `ci/check-m205.py` and `tests/integration/m205_evidence.py` for offline validation. Register `T-M2-05.evidence` in `cmake/tests/Python.cmake`. Stage CI output under `artifacts/ci/` and publish package evidence under `artifacts/M2/M2.05/`.

**Interfaces** `python3 ci/check-m205.py --preset PRESET --results DIR` validates CTest JSON inventory, executed JUnit cases and per-run structured summaries. Mirror [M2.03 evidence](../../../artifacts/M2/M2.03/gate-inputs.json) for locks and raw snapshot references. Add `--manifest artifacts/M2/M2.05/gate-inputs.json` as a separate mode to verify source locks, raw Git objects and summary references. Use the configured Python interpreter in CTest.

- [ ] In `test_incomplete_evidence` mutate one field per copy of a valid synthetic result. Assert `self.assertNotEqual(exit_code, 0)` for a missing, duplicated or skipped case, 99,999 operations, mismatched digests, absent negative control, missing CPU or mock stress, sanitizer diagnostic, missing raw reference and wrong architecture. Run `check_m205 "$preset" '^T-M2-05[.]evidence$'` against a count-only validator and observe the skipped-case failure.
- [ ] Require exactly eight portable suffixes under `T-M2-05.` — `clock`, `evidence`, `faults`, `invariants`, `minimize`, `qualification`, `replay` and `stress`. Check exact names and executed outcomes. Forbid MLX cases in Linux inventory. Require structured summaries for the two qualification passes, coverage buckets, mutation results and stress rounds. Separate the test-run validation from the final manifest check so CI does not depend on a future evidence commit.
- [ ] Add the following loop to the Linux workflow using its existing native ARM64 builds. Keep existing job checks. Run the portable predecessor filter with applicable labels in debug and sanitizer builds. Capture inventory, commands, exit codes and logs even on failure. Use fail-fast sanitizer options and scan captured logs for diagnostics. Set per-test and job timeouts from measured full runs with headroom. Split presets into independent jobs if necessary to preserve the full workload.

```sh
set -euo pipefail
prior='^T-(M0-06[.]|M0-03[.]oracle_.*contract|M1-02[.]|M1-05[.]cursor|M1-06[.]sampler|M2-0[1-4][.])'
focused='^T-M2-05[.]'
test "$(uname -m)" = aarch64
export ASAN_OPTIONS=detect_leaks=1:halt_on_error=1
export UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1
export TSAN_OPTIONS=halt_on_error=1
for p in linux-arm64-debug linux-arm64-release linux-arm64-asan linux-arm64-tsan; do
  d="$PWD/artifacts/ci/$p/m205"
  mkdir -p "$d"
  cmake --preset "$p" -DEDGELLM_MLX=OFF
  cmake --build --preset "$p"
  ctest --preset "$p" --no-tests=error --output-on-failure \
    -L 'unit|golden|integration|conformance|property|fault' -R "$prior"
  ctest --preset "$p" --show-only=json-v1 > "$d/inventory.json"
  EDGELLM_M205_RESULTS="$d" ctest --preset "$p" --no-tests=error \
    --output-on-failure -V -R "$focused" --output-junit "$d/tests.xml" \
    2>&1 | tee "$d/acceptance.log"
  python3 ci/check-m205.py --preset "$p" --results "$d"
done
```

- [ ] Have each test write its own result under `EDGELLM_M205_RESULTS` with a build-local fallback. Verify actual sanitizer flags in the build and fail on any finding. ASan includes UBSan. TSan runs in its own build. Add a nightly UTC schedule, draw one unsigned 64-bit seed once per workflow, print and save it before testing, and pass it to qualification via `EDGELLM_M205_NIGHTLY_SEED` on each preset. Upload sanitized results on success and failure. Reproduce the nightly path manually on the candidate revision.
- [ ] Run portable debug and release on Apple silicon as below, capturing the same inventory, JUnit and summaries as Linux using the root virtual environment. Separately enable MLX on a Metal-capable Mac and rerun the predecessor device controls. Keep their status distinct from CPU/mock sanitizer results.

```sh
set -euo pipefail
for p in macos-arm64-debug macos-arm64-release; do
  configure_m205 "$p" -DEDGELLM_MLX=OFF
  check_m205 "$p" "$prior"
  d="$PWD/artifacts/ci/$p/m205"
  mkdir -p "$d"
  ctest --preset "$p" --show-only=json-v1 > "$d/inventory.json"
  EDGELLM_M205_RESULTS="$d" ctest --preset "$p" --no-tests=error \
    --output-on-failure -V -R "$focused" --output-junit "$d/tests.xml" \
    2>&1 | tee "$d/acceptance.log"
  "$repo/.venv/bin/python" ci/check-m205.py --preset "$p" --results "$d"
done
configure_m205 macos-arm64-debug -DEDGELLM_MLX=ON
check_m205 macos-arm64-debug '^T-M2-(02[.]mlx_registration|03[.]mlx_fence|04[.]footprint)$'
```

- [ ] Commit `ci: [M2.05] require native ARM64 replay and sanitizer results`. Qualify the exact committed source and record the tested SHA and CI run IDs. Review lifetime changes with the backend owner. Keep original failures, subsequent fixes and reruns distinguishable. Verify every required name individually, including the merged M2.04 cases.
- [ ] Snapshot sanitized raw logs, red controls, minimal synthetic witnesses, traces, inventories and environment records in a dedicated reachable commit under `artifacts/M2/M2.05/raw/<preset>/`. Check for private data before committing. Record the full snapshot SHA, paths, byte counts and SHA-256 values. Verify retrieval with `git show "$snapshot:artifacts/M2/M2.05/raw/$preset/acceptance.log" | shasum -a 256` and verify each remaining raw entry similarly before pruning. Preserve history through merge.
- [ ] Retain the files below in a subsequent summary commit. Validate the final manifest against Git objects, prune only summarized raw files, update the package checkboxes to match observed results and commit `docs: [M2.05] record replay qualification and raw evidence revision`.

| Retained file | Contents |
|---|---|
| `README.md` | Scope, source and raw revisions, commands, seed replay and minimization examples, red/green outcomes, limitations and review status |
| `gate-inputs.json` | UTC times, hosts, OS/SDK/compiler, native architecture, dependency and fixture locks, schema/profile hashes, CI URLs, raw manifest and retrieval commands |
| `replay.json` | Generator version, seeds, action and transition counts, independent digests, first difference if any, mutation code and sequence, fault coverage, peak bytes/slots and final ownership counts |
| `stress.json` | Backend, preset, rounds, accepted/rejected/detached totals, terminal counts, drain and retry results, handles by kind, instrumentation and sanitizer findings |
| `gate.json` | Per-case target, backend, profile, required status, reason and evidence links plus package decision |

**Exit rule** Require all predecessors and both catalog targets, exact replay and fault detection, the operation floor per run, successful drains, and clean separate ASan/UBSan and TSan runs. A failed required check is `FAIL`. Missing hardware or unexecuted checks are `NOT_RUN`. Reserve `N/A` for explained optional rows. Only mark M2.05 `PASS` when every required row passes. Leave the overall M2 gate open for M2.06.
