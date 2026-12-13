# M2.03 Fence-backed execution transaction implementation plan

> **For agentic workers** Use `superpowers:subagent-driven-development` (recommended) or `superpowers:executing-plans` to implement this plan task by task. Track progress with the checkboxes.

**Goal** Make every accepted dense step publish once after a verified fence, abort safely, or retain all resources in quarantine until verified teardown.

**Architecture** One logical owner controls admission, request state and publication. One device worker owns all backend calls, including release. A move-only transaction holds the immutable batch, both sequence handles and the charge until the owner can select the validated candidate or discard it.

**Tech stack** C++20, draft C11 backend ABI, CMake/CTest, native Linux ARM64 CPU reference and mock, native macOS ARM64 with MLX 0.30.5.

**Spec** [Issue #20](https://github.com/skg7on/EdgeLLM/issues/20) · [M2.03 work package](../../implementation/detailed/M2-engine-memory.md#m203--completion-adapter-and-transactional-state) · [Fault requirements](../../implementation/high-level/M2-engine-memory.md) · [RFC 0.2 §14](../../design/draft/02-detailed-architecture.md#14-rfc-02-implementation-contracts-normative-design) · [Execution guide](../../implementation/high-level/00-execution-guide.md)

## Global constraints

- Follow RFC §§14.1–14.4, 14.6–14.7 and ADRs [0002](../../adr/0002-mlx-api.md), [0004](../../adr/0004-execution-ownership.md) and [0005](../../adr/0005-memory-and-capabilities.md). Keep one prepared plan and at most one submitted command, dense batch 1. No fallback, speculative verification, paging or device sampling.
- Only the owner changes logical state. Only the worker touches device resources. Never wait for a backend under an ingress, owner, table or mailbox lock. Bound handoffs, history, traces and lease records.
- Use checked factories, move-only ownership, `Result<T>` and typed errors. Keep C++ exceptions and vendor objects behind the C boundary. Keep MLX headers and links private to Apple targets. Python is for offline tools only.
- Use the [project rules](../../../.claude/rules/) for isolation, new source headers and narrow commits. Get backend-owner review of the descriptor, lifetime and fence changes.
- Deliver a single-request reservation seam for M2.04. Leave the shared ledger and pressure policy to M2.04, 100,000-operation replay to M2.05, the public constructor, installed consumer and CLI routing to M2.06, and batching to M3. The ABI remains a draft.

## Review focus

| Failure at the boundary | Required behavior | Tasks |
|---|---|---|
| Submit throws after accepting work and leaves the event output empty | Keep both roots, metadata and credit alive. Close admission immediately. | 1, 3, 5 |
| An old result arrives during a new epoch on the same slot | Only a demonstrably resolved duplicate is harmless. A live mismatch cannot retire the new command. | 1, 4, 5 |
| A full mailbox or cancel wins after sampling | No candidate, RNG, history or token leaks through. Preserve already queued tokens and one terminal. | 4, 5 |
| The last layer's V root is missing or lazy while logits are ready | Withhold completion. A missing fence keeps every lease charged. | 6 |
| A partial write fails during replay after output has streamed | Preserve verified history and the client prefix. Recompute only a legal continuation. | 4, 5 |

---

## Starting point

At [`691de77`](https://github.com/skg7on/EdgeLLM/tree/691de77cc3a9df43dee67d79bebb7f34d51c9bfb), the [M2.01 gate](../../../artifacts/M2/M2.01/README.md) covers scripted steps at `b0747b9` and [M2.02](../../../artifacts/M2/M2.02/README.md) covers the registry at `f47ec4e`. The issue's pinned M2.03 section still applies. Use the current split CMake files below. The [catalog](../../../configs/gates/v0.1.json) lists Mac for M2.03. The work package also explicitly requires native Linux mock checks.

| Observation in the checkout | Design consequence |
|---|---|
| [engine.cpp](../../../src/runtime/engine.cpp) claims a ticket with emit policy 0, treats any failed `start` as resolved and ignores mismatched results. The request state drops the accepted sampler and seed. | Keep the M2.01 reducer, control checks and reserved terminal slot. Separate proven rejection, pending, fenced and unproven outcomes. Carry real query data and sampling state. |
| [descriptors.hpp](../../../src/execution/descriptors.hpp) already supplies `CheckedBatch` and `ExecutionResult`. [BackendSession](../../../include/edgellm/backend/capabilities.hpp) binds a result to one event. | Reuse these types for BatchIR and validated readback. Keep the transfer observers and allocating-side close order. |
| [Mock](../../../backends/mock/registration.cpp) advances `prior_kv` and [CPU](../../../backends/cpu_ref/registration.cpp) overwrites `past` in `submit_thunk`. Draft submit returns only status and event. | A later cancel or failed validation cannot undo that write. Give the worker a distinct destination. Publish by swapping opaque owners, without calling a backend inside the commit. |
| [MLX registration](../../../backends/mlx/registration.cpp) opens and loads but rejects execution. [DenseAppend::publish](../../../backends/mlx/cache/dense_cache.cpp) already materializes replacements after [#80](https://github.com/skg7on/EdgeLLM/issues/80). | Reuse M1's validated dense forward and fence contract. The registration path needs its own end-to-end test. No second lazy replacement may appear after the worker's fence. |

**Planning baseline, 2026-12-13.** The debug filter below passed 21/21 on macOS ARM64 with Metal access. Inventory listed zero `T-M2-03.*` cases. Separate Clang syntax probes combining engine, cursor and backend headers reproduced conflicting `Event` and `Sequence` declarations. Combining runtime and model headers also reproduced a duplicate `Limits`. These are integration preconditions, separate from the required failing behavior test.

## Transaction decisions

| Observation | Owner action | Earliest release |
|---|---|---|
| Estimate/reserve/prepare fails, control wins before transfer, or backend proves no work | Abort without publication. Resolve the original claim once. | After rolling back acquired resources in reverse order |
| Accepted with validated event, pending poll, poll timeout or caller timeout | Stay submitted. Keep polling independently of the consumer. A request control moves the request into Draining and publishes its terminal once. | None |
| Matching terminal fence and complete, valid success | Prepare publication, recheck controls and capacity, commit once. | After the fence and closure of the obsolete references |
| Matching fence after cancellation, fenced error or malformed payload | Suppress output. Resolve only the original lease. Preserve proven state or invalidate as specified in Task 4. | After fenced abort and actual release |
| No reliable completion, fatal device loss or unknown live event | Quarantine the entire outstanding command, stop admission and dispatch. | Only after verified context destruction |
| Already resolved command reported again | Count and discard. Never re-adopt a result or answer a different request. | No new release |

The **fence identifies the physical command**. The **result authorizes a logical change**. A bad item under a proven live fence can fail that command safely. A plausible item from a different event proves nothing about the live command.

## Test loop

Run on each native host. On Mac use a Metal-capable session and the [locked environment](../../building.md#mlx-lm-tests-and-benchmarks). Reconfigure after changing test registration. The build step precedes every run.

```sh
case "$(uname -s)" in
  Darwin)
    preset=macos-arm64-debug
    repo=$(git worktree list --porcelain | sed -n '1s/^worktree //p')
    cmake --preset "$preset" -DPython3_EXECUTABLE="$repo/.venv/bin/python" ;;
  Linux)
    preset=linux-arm64-debug
    cmake --preset "$preset" -DEDGELLM_MLX=OFF ;;
esac
run_m203() {
  cmake --build --preset "$preset" &&
    ctest --preset "$preset" --no-tests=error --output-on-failure -R "$1"
}
run_m203 '^T-(M0-02[.]completion|M0-06[.]|M1-04[.]golden|M1-05[.]|M1-06[.]sampler|M2-0[12][.])'
```

Use release-active `CHECK` assertions like [builtin_execution.cpp](../../../tests/conformance/builtin_execution.cpp). Archive initial failure and green output. A compile error, zero matches or a skipped required case cannot supply behavioral evidence. Each task ends with a narrow commit after `git diff --cached --check`.

## Implementation sequence

The plan splits work into seven reviewable changes. Tasks 1–2 establish the lease and reservation. Task 3 makes the private write observable through the ABI. Tasks 4–5 connect it to the owner and worker. Native integration in Task 6 depends on the portable quarantine tests. Task 7 records independent results.

### Task 1 — Prove lease retention with the first failing test

**Files** Create `tests/fault/completion_protocol.cpp` and `src/execution/completion.{hpp,cpp}`. Modify `cmake/PortableTargets.cmake` and `cmake/tests/Portable.cmake`.

**Interfaces** Add `execution::CommandLease` in namespace `edgellm::execution`. Its key is an engine-local nonwrapping serial plus the original `RequestKey`, epoch and, after acceptance, event handle. Provide `observe(Observation) -> Result<Phase>` for the RFC transaction phases. Keep this separate from request lifecycle `edgellm::Phase`.

- [ ] Register `T-M2-03.protocol` on the portable target `edgellm_m2_completion_protocol`. Start with a compiling adapter that incorrectly retires at submit. Script reserve → prepare → accept → cancel twice → poll timeout → pending → matching terminal fence. Repeat with deadline and shutdown. Use barriers and manual time. Capture values at each boundary.

```cpp
// test_cancel_timeout_then_fence
CHECK(leases_before_fence == 1 && emitted_delta == 0);
CHECK(charged_before_fence == charged_at_submit && reuse_attempt_denied);
CHECK(leases_after_fence == 0 && releases == 1 && terminals == 1);
// test_accepted_without_event
CHECK(quarantined && !admission_open && live_roots == 2);
CHECK(!unverified_drain_released && releases_after_verified_teardown == 1);
```

- [ ] Run `run_m203 '^T-M2-03[.]protocol$'` first on Linux ARM64. Save the premature-release assertion. Add a second script that drops the event after accepting a write.
- [ ] Replace the eager behavior with the transition table above. Keep pending and timeout idempotent. Bind identity before submit and record proof separately from operation success. Allocate serials only for actual claims, retain a contiguous resolved watermark for the one-command stream and reject wrap. Use the original worker envelope for retired deliveries. Never infer retirement from a result's self-reported epoch. Treat serial zero, a gap or a reused serial with a different live event as an invariant failure.
- [ ] Run the same filter. Require both scripts green with the production reducer. Keep the early-release behavior only as a negative control for the trace checker in Task 7. Repeat these cases through the real engine in Task 5.
- [ ] Commit `test: [M2.03] enforce lease retention across pending and lost events`.

### Task 2 — Own the batch and reserve a private write

**Files** Create `src/execution/{plan,reservation}.{hpp,cpp}` and `tests/unit/execution_plan.cpp`. Modify `include/edgellm/backend/{cpp_adapter,capabilities}.hpp`, `src/execution/descriptors.{hpp,cpp}`, `src/runtime/{engine_internal.hpp,engine.cpp}`, `tests/conformance/{backend_handles,backend_descriptors,builtin_execution}.cpp`, `tests/unit/{engine_fixture.hpp,request_lifecycle.cpp}`, `tests/integration/engine_queues.cpp` and both portable CMake modules from Task 1.

**Interfaces** Use `execution::StepIntent` for the checked ticket values `{key, epoch, prior_kv, query_count, emit}`. Define `ExecutionPlan::from(const BackendSession&, StepIntent, Cursor, ellm_handle source, std::span<const TokenId> query) -> Result<ExecutionPlan>`, `CheckedBatch::view() const noexcept -> ellm_batch_desc` and `StepReservation::acquire(LocalBudget&, MemoryEstimate, WriterSlot&) -> Result<StepReservation>`. The plan and reservation types live in `edgellm::execution`.

- [ ] Register `T-M2-03.plan` against `edgellm_builtins_portable`. Test a caller overwriting its arrays and moving the plan. Use a second reservation test for exact capacity, one byte over, arithmetic overflow even at `UINT64_MAX`, no free slot, move and rollback.

```cpp
// test_owned_query_at_nonzero_offset
CHECK(view.tokens[0] == 104 && view.positions[0] == 3);
CHECK(view.items[0].prior_kv == 3 && view.items[0].query_count == 2);
CHECK(view.page_count == 0 && view.slot_count == 0);
// test_rollback_once, starting with 60 resident bytes and a 100-byte limit
CHECK(exact_fit && !one_more_byte && !overflow && !second_writer);
CHECK(budget.charged_resident_bytes() == 60 && budget.reserved_peak_bytes() == 0);
```

- [ ] Run `run_m203 '^T-M2-03[.]plan$'` with a borrowed-input seam and the original saturating budget. Observe changed metadata or erroneous overflow acceptance. Start with a backend-only fixture so the known header conflicts do not mask this failure.
- [ ] Resolve the integration collisions by renaming the draft adapter's `Sequence` and `Event` to `SequenceHandle` and `EventHandle`, and the private runtime `Limits` to `EngineLimits`. Preserve the client `Event`, logical `Sequence`, model `Limits` and C layout. Compile the engine, model spec, cursor and descriptor headers together in the test. Use `ExecutionPlan` and `StepReservation` to distinguish wrappers from raw owning `Plan` and `Reservation` aliases.
- [ ] Construct dense absolute positions `[prior_kv, prior_kv + query_count)`, require nonempty in-vocabulary input, checked bounds, matching cursor and negotiated profile. Reject unsupported emission or shape before dispatch. Use `CheckedBatch::from` as sole packed storage. Produce descriptors from its const spans at the point of use. Never cache a self-pointer across moves.
- [ ] Adapt [LocalBudget](../../../src/state/local_budget.hpp) with [checked arithmetic](../../../src/model/checked_arith.hpp). Check resident + pending + new resident + temporary + margin and a separate owner-held `WriterSlot` with capacity one. For the test use 60 + 20 + 16 + 4 = 100. Precheck sums with `detail::checked_add` before calling `LocalBudget::reserve`. Hold the margin with the outstanding peak. Include owned metadata and readback once. For independent replacement sequences charge the full new KV while the old KV remains resident. Reject estimate growth before allocation.
- [ ] Make pre-transfer destruction roll back both peak and resident delta exactly once. After handoff retain the reservation in the command through cleanup or quarantine. On commit transfer the new resident charge to the winning sequence and release the old charge only after worker confirmation. On abort release the rejected candidate's charge after cleanup. Never call a backend from a logical budget destructor.
- [ ] Run `run_m203 '^T-(M2-0[12][.]|M2-03[.](protocol|plan)$)'`. Require the new cases and predecessor tests green. Commit `feat: [M2.03] own dense batches and reserve private ranges`.

### Task 3 — Make submit outcomes and the private destination explicit

**Files** Modify `include/edgellm/backend/abi.h`, `backends/common/{abi_guard,registration_support}.hpp`, `backends/{mock,cpu_ref}/registration.cpp`, `src/execution/{capabilities,descriptors,completion}.cpp`, `src/execution/completion.hpp`, `tests/conformance/{abi_c11.c,registry.cpp,capabilities.cpp,builtin_execution.cpp,backend_descriptors.cpp}`, `tests/fault/completion_protocol.cpp` and `cmake/tests/Portable.cmake`. Update [ADR 0004](../../adr/0004-execution-ownership.md), [ADR 0005](../../adr/0005-memory-and-capabilities.md) and the [M6.01 handoff](../../implementation/detailed/M6-backend-sdk.md).

**Interfaces** Propose a negotiated internal extension to the existing sized C descriptors. Preserve the ABI 1.1 base layouts, 136-byte required table prefix and existing slots. Use `execution::SubmitOutcome = std::variant<RejectedNoWork, AcceptedEvent, Unproven>`. Only `AcceptedEvent` owns a validated `EventHandle`.

- [ ] Add `T-M2-03.submission`. Use the registered mock and CPU tables, hold a successful step without publishing, discard it, then retry against the same original prefix. Test a wrong-owner, stale, nonempty or aliased destination and failure immediately before and after transfer.

```cpp
// test_candidate_is_private
CHECK(source_after_submit == 0 && source_after_abort == 0);
CHECK(retry_processed == 8 && candidate_after_fence == 8);
CHECK(invalid_destination_dispatches == 0);
// test_submit_proof
CHECK(rejected_rollbacks == 1 && ambiguous_rollbacks == 0);
CHECK(bad_event_releases == 0 && adoption_count == 1);
```

- [ ] Run `run_m203 '^T-M2-03[.]submission$'`. The existing eager submit makes a retry from zero fail. Observe the failure on both backends before changing them.
- [ ] Define `ELLM_FEATURE_TRANSACTION = 1u << 9`. Check the table, device and model feature intersection before using extended operations. Add the bit to the known mask and enforce table support in negotiation. It extends existing operations and needs no new pointer slot. Update the registry test that currently expects zero provided features on mock. Deny transaction requests on legacy profiles before reservation. Keep unsupported profiles closed.
- [ ] Add the following C11 records. Pass the address of the first member, declare the full record size in its header and validate size, tag and output pointers before accessing the extension. Pin offset zero, LP64 sizes 48 and 40 respectively, zeroed outputs, truncated inputs and guard bytes in the C11 test. A plain drain stays nondestructive. Require an explicit teardown request on an already quarantined context.

```c
typedef struct {
  ellm_submit_desc base;
  uint32_t tag, reserved;       /* ELLM_TX_SUBMIT, zero */
  ellm_handle candidate;        /* empty, distinct, same model */
  uint32_t *outcome_out;        /* UNPROVEN by default */
} ellm_tx_submit_desc;
typedef struct {
  ellm_drain_desc base;
  uint32_t tag, reserved;       /* ELLM_TX_TEARDOWN, zero */
  uint32_t *destroyed_out;      /* zero until destruction is proven */
} ellm_tx_teardown_desc;
```

- [ ] Use typed constants `ELLM_TX_SUBMIT = 1`, `ELLM_TX_TEARDOWN = 2` and outcomes `UNPROVEN = 0`, `NO_WORK = 1`, `ACCEPTED = 2` with the `ELLM_TX_` prefix. Only a documented pre-transfer failure with explicit no-work proof and zero event permits rollback. Require OK + accepted + valid, plan-bound event for submission. Treat exceptions after possible transfer, a bad handle, conflicting fields or missing proof as unproven. Validate raw handles **before** `OwnedHandle::adopt`, which can release a wrong-kind same-owner handle. Pin unknown outputs with their originating context. On the backend, bind event → plan and destination in the handle table and keep a record reachable by plan even if the event output is lost.
- [ ] Adjust the mock and CPU estimates to cover the full replacement, temporary forward buffers and selected output. Create an empty destination via `create_sequence` after reservation. Make each built-in validate both sequence generations, model, plan, reservation and write range, and pin the destination through the event as a second parent. Bound one submit per plan. Stage mock length or CPU `RefPast` in the destination only. Return `ELLM_STATE_REPLACED` on success. Use `ELLM_SELECTION_NONE` for intermediate prefill. Never permit an unextended call to perform an eager live write. Reject missing transaction storage before work and migrate the raw conformance driver to carry the accepted destination into decode. Keep its pending, rejection, transfer-reclamation and lifetime assertions.
- [ ] Separate poll call status from `completion_state` and `operation_status` in `BackendSession::poll`. A pending/timeout call grants no terminal proof even if output bytes look terminal. On a proven error without a result, skip adoption. On a terminal OK envelope, adopt once and call `read_result` against the original batch, including when a negative operation status carries state disposition. Reject contradictory envelopes. Close result → event → plan → backend reservation before discarding a sequence. An unclosed child keeps its parents and charge live.
- [ ] Run `run_m203 '^T-(M0-06[.]|M2-02[.]|M2-03[.])'`. Require the raw CPU pair 173, 93 and mock pair 258, 259 for `templated_hello`, valid C11 prefixes and zero live transient handles after cleanup. Commit `feat: [M2.03] separate private sequence writes from submit acceptance`.

### Task 4 — Prepare a complete owner decision before publishing

**Files** Create `src/state/sequence_state.{hpp,cpp}` and `tests/unit/transaction_commit.cpp`. Modify `src/execution/completion.{hpp,cpp}`, `src/runtime/request_table.{hpp,cpp}`, `tests/unit/request_lifecycle.cpp` and the portable CMake modules. Reuse [Sequence](../../../src/state/sequence_cursor.hpp) and [sample](../../../src/sampling/reference.hpp).

**Interfaces** `SequenceState` in `edgellm::execution` retains one logical `Sequence`, generated IDs, the current opaque sequence owner, sampler options, request RNG, EOS and output cap. `execution::apply_completion(ExecutionPlan&, ExecutionResult) -> Result<void>` runs on the logical owner. Bind the owner-only commit context after the worker returns the fenced plan. Never give a device thread mutable request references. `PreparedPublication::publish() && noexcept` installs the prepared decision.

- [ ] Register `T-M2-03.commit`. Cover the five-token 2/2/1 prefill, one decode, invalidation, replay and a second fresh output. Inject wrong generation, epoch, cursor, count, duplicate/missing row, invalid disposition, NaN logits, lost mailbox capacity and cancel after sampling. Compare RNG with an untouched copy on abort.

```cpp
// test_prefill_decode_then_replay
CHECK((committed == std::vector<unsigned>{2, 4, 5, 6}));
CHECK((output_positions == std::vector<unsigned>{5, 6}));
CHECK(rewound.committed_kv == 0 && rewound.history_len == 7 && rewound.emitted == 2);
CHECK(first_new_position == 7 && replay_duplicate_tokens == 0);
// test_reject_before_publication
CHECK(same_live_handle && same_cursor && same_history && same_next_draw);
CHECK(new_tokens == 0 && candidate_released_once);
```

- [ ] Run `run_m203 '^T-M2-03[.]commit$'`. Demonstrate a rejected candidate changing the live prefix or replaying an emitted ID before adding the prepared decision.
- [ ] Retain the prompt in `Sequence` and reserve bounded generated storage once. Select `query_count = min(history_len - committed_kv, query_limit)` with a positive negotiated limit. Build the slice from known history across the prompt/generated boundary. Set `none` until the frontier, then `next_token` only when new output is due. Do not dispatch after EOS, max-new or zero output.
- [ ] Verify the trusted lease, table key and epoch, unchanged source handle and **all four** cursor fields. Validate every row against the frozen batch, require exact success count and a complete replacement. Reject a token selection without negotiated sampling. Stage `sample(logits, options, rng_copy)`, history append and `Sequence::prepare_commit`. EOS produces a terminal without emitting its ID. At the length cap publish the last ordinary token, then the terminal, matching M1. Never combine `CompletedStep::terminal` and `emitted_token`.
- [ ] Recheck shutdown, detach/cancel, deadline, phase and capacity at the publication decision under the owner's existing locks. Prepare any fallible reducer work and trace capacity first. Once the table accepts the transition, only noexcept handle swaps, prepared cursor publication, preallocated history/RNG updates and mailbox writes remain. Notify after unlocking. Keep the reserved terminal cell and previously visible tokens on overflow. Send displaced handles to the worker for retirement outside all locks.
- [ ] For a proven private-only failure, discard the candidate and keep the original intact. For `ELLM_STATE_INVALID` or an unverified partial write to the source under a real fence, retire that source and call `invalidate_kv(0)`. Preserve history, emitted count and published RNG. Allow one explicitly recoverable fenced mock fault (`ELLM_STATUS_IO_ERROR` with an invalid source disposition on the scripted mock only) to rebuild on fresh storage via a fenced `Retry` transition from InFlight to Preempted, then Replay and Admit. Release exactly one lease on Retry. Repeated error, incomplete history, terminal/control or fatal loss forbids replay. Test the new reducer pairs and stale epochs. For the first invalidation assert that both prior output positions survive replay. For a second invalidation assert exactly one failure terminal.
- [ ] Run `run_m203 '^T-(M1-05[.]cursor|M1-06[.]sampler|M2-01[.]lifecycle|M2-03[.]commit)$'`. Require unchanged state on rejected private writes and identical suffix to uninterrupted generation on legal replay. Commit `feat: [M2.03] commit validated state and output together`.

### Task 5 — Drive the worker, controls and quarantine through the engine

**Files** Create `src/execution/device_worker.{hpp,cpp}` and `tests/integration/engine_transaction.cpp`. Modify `src/runtime/{engine.cpp,engine_internal.hpp,event_loop.hpp,request_table.hpp,request_table.cpp}`, `src/execution/{plan,reservation,completion}.{hpp,cpp}`, `backends/mock/registration.cpp`, `tests/{fault/completion_protocol.cpp,unit/request_lifecycle.cpp,integration/engine_queues.cpp}` and both portable CMake modules.

**Interfaces** Add private `EngineAccess::start_backend(EngineLimits, std::shared_ptr<Clock>, BackendConfig) -> Result<std::unique_ptr<Engine>>`. `BackendConfig` owns a registry, explicit ID, model source, profile request, application byte limit, query limit and optional EOS. Keep scripted `EngineAccess::start` for M2.01. Use one owner loop and one commit decision for both paths. Adapt scripted `StepResult` to a fenced, already sampled reply and retain the existing scripted tests.

- [ ] Register `T-M2-03.engine` and `T-M2-03.quarantine` on `edgellm_m2_engine_transaction` with separate case arguments. Wrap the registered mock table with a test-only barrier and fault script. Pause before transfer, after acceptance, during poll, after fence and before retire acknowledgment. Run the Task 1 checks against actual telemetry, owner residency and client events. Use a manual clock and condition variables with bounded test waits.

```cpp
// test_shutdown_during_pending
CHECK(shutdown_status == StatusCode::timeout && live_leases == 1);
CHECK(second_request_expired && dispatches_while_busy == 0);
CHECK(retry_shutdown_ok && live_after_drain == 0 && duplicate_terminals == 0);
// test_event_lost_after_write
CHECK(!new_submit_accepted && queued_dispatches == 0 && quarantined_bytes > 0);
CHECK(plain_drain_did_not_release && failed_teardown_did_not_release);
CHECK(releases_after_proof == 1 && successful_restarts == 0);
```

- [ ] Run `run_m203 '^T-M2-03[.](engine|quarantine)$'`. Expose the old failed-start path releasing a possibly accepted step. Include a case with a pending deadline for a second request while the worker is paused.
- [ ] Open the session on one `std::jthread`. Serialize sequence creation, estimate, physical reserve, prepare, submit, bounded poll, readback and cleanup there. Use one command cell and one reply cell with explicit ownership transfer. Publish a reply before signaling `WakeSignal`, after dropping the worker lock. The worker drives pending polls to the next observation without relying on new ingress. Keep backend objects in stable storage while a descriptor may borrow them.
- [ ] Keep `Dispatch` as the original request-table lease. Allocate no second table lease. Preserve sampling options and seed from `Accepted`. Let the owner issue a query from retained history. Bound and reserve the host metadata allowance before copying the query. The worker builds the checked batch and returns the incremental estimate. Exclude the prepaid host allowance from the second charge. The owner grants the charge and private range before physical reserve/prepare. Recheck controls at a serialized prepared-to-submit decision. If controls win, roll back without submission. Once transferred, a racing control suppresses publication and waits for proof. No backend call runs in this decision section. Worker-side cleanup of an unsubmitted plan must complete before returning the reservation and resolving a pre-submit control.
- [ ] Replace the real path's generic failed-`start` conversion with typed replies for no work, accepted, fenced success/error, unproven and retired. Keep the physical command pinned on the worker until the owner returns its decision. Return immutable batch ownership and the opaque candidate by move in the fenced reply. Route every unselected owner and every terminal request’s sequence back to the worker for close. Block the next claim and slot recycling until the retire acknowledgment. A refused close keeps the owner and charge for retry. Never count a cleared stale handle as proof of reclaim. Shutdown must also wait for this cleanup even when table leases have reached zero.
- [ ] Resolve the command by trusted serial and event binding first. For a fenced payload mismatch, fail the original command with `internal_invariant` and suppress all output. For an unknown live event or missing proof, enter quarantine. A known resolved duplicate changes only a diagnostic count. Test a stale event from a prior slot generation during the next live command and a wrong epoch in the current result separately.
- [ ] Close ingress under the admission decision lock and disable claims on quarantine. Return `device_lost` for lost devices and `internal_invariant` for protocol violations on new submissions before allocating an ID. Give waiting requests one failure terminal and the affected live request one failure terminal unless a control already won. Extend the reducer with `Quarantine` to enter Draining without decrementing its lease and `TeardownVerified` to retire it into Failed or the already chosen control outcome. Preserve the first terminal reason. Include queued, detached and already-draining cases. Ensure the shutdown drain loop processes proof and retirement replies even when the initiating shutdown call has timed out.
- [ ] On the worker require successful teardown **and** explicit destruction proof for that device generation, including unreachable events/results and any ongoing writes. The mock fault script must withhold proof until all work stops. Keep releasable host records until child-first cleanup. A timeout, ordinary drain OK, invalid handle or shutdown request cannot authorize release. Keep the failed engine closed. If proof is unavailable, retain the engine, report shutdown timeout and document controlled process termination. Never detach a thread onto destroyed storage.
- [ ] Run `run_m203 '^T-M2-0[123][.]'`. Require the test matrix below, two real CPU and mock steps, normal wakeup with idle ingress and shutdown retry without redispatch. Commit `feat: [M2.03] integrate device fencing and quarantine with the owner loop`.

| Inject at | Additional assertions for the fault matrix |
|---|---|
| Estimate, logical reserve, physical reserve, prepare, pre-submit control | No submitted event. Original bytes, source and cursor restored. A fresh request can use the range. |
| Explicit rejection, exception after acceptance, missing/foreign event | Only proven rejection rolls back. Ambiguity blocks admission and leaves both sequences live. |
| Pending, timeout, repeated cancel, deadline, detach, shutdown | One lease, no new token, one terminal, no early slot reuse. Only the matching fence drains. |
| Completed error with and without result, partial write, read or sample failure | No publication. Preserve or invalidate according to proof. No dangling transfer record. |
| Stale generation, wrong epoch/prior/count, duplicate result, wrong event | Never mutate a successor. Distinguish invalid payload, resolved delivery and unproven live identity. |
| Commit, mailbox overflow, release refusal, device loss, teardown retry | No partial commit or double close. Retiring storage stays charged until release. Fatal loss never restarts streaming. |

### Task 6 — Fence every native MLX output and KV root

**Files** Create `backends/mlx/runtime/{executor,events}.{hpp,cpp}` and `tests/integration/mlx_fence.cpp`. Modify `backends/mlx/registration.cpp`, `tests/conformance/mlx_registration.cpp`, `cmake/MlxTargets.cmake` and `cmake/tests/Mlx.cmake`. Reuse [MlxContext](../../../backends/mlx/runtime/context.cpp) and [forward_dense](../../../backends/mlx/model/decoder.hpp).

**Interfaces** In `edgellm::mlx_backend`, `prepare_dense(const MlxModel&, const MlxPast&, const StepInput&) -> Result<MlxStep>` builds the lazy candidate. `DenseEvent::enqueue(MlxContext&) -> Status` submits owned roots and `DenseEvent::observe(MlxContext&) -> Status` synchronizes and validates availability. Keep the event and roots reachable from the plan even if enqueue fails ambiguously.

- [ ] Register `T-M2-03.mlx_fence` on `edgellm_m2_mlx_fence` only on MLX builds. Link the Apple composition once. Drive `EngineAccess::start_backend` with the [M1.02 shards](../../../fixtures/m1-02/README.md) and the negotiated FP32 tiny-GQA profile. Compare with the [locked slices](../../../fixtures/tiny-gqa/oracle/slices.json) and the CPU path using `fixtures/tiny-gqa/manifest.json`. Test full prefill, split 3/3/2 prefill with two non-emitting steps and one-token decode.

```cpp
// test_native_fence_and_parity, per step
CHECK(submit_sequence < observed_fence && observed_fence < owner_decision);
CHECK(available_k == layers && available_v == layers);
CHECK(available_outputs == (emit ? 1u : 0u) && early_releases == 0);
CHECK((greedy_ids == std::vector<TokenId>{173, 93}));
CHECK(logits_in_tolerance && every_layer_k_and_v_in_tolerance);
```

- [ ] Run `run_m203 '^T-M2-03[.]mlx_fence$'` on the target Mac. Expect execution negotiation or estimate to fail with `unsupported_capability` before enabling the path.
- [ ] Implement the guarded dense entries in `edgellm_mlx_registration` with the same typed handle hierarchy, candidate semantics, readback bounds and cleanup as Task 3. Validate the exact model, profile, dimensions, layer counts, position bounds and FP32 KV before advertising this first transaction row. Keep other unqualified rows ineligible. Replace the M2.02 blanket rejection assertion with malformed descriptor, unsupported profile, unchanged telemetry and no-allocation checks.
- [ ] Use M1's full-root `forward_dense` for the private destination. It already returns complete K/V including the prefix. Select only row `Q-1` at the frontier. Check each K **and** V shape `[1, Hkv, prior_kv + Q, head_dim]`, dtype, layer count and selected logits shape `[1, vocab]` before publication. Budget the old resident prefix plus the full new allocation, checked as `2 × layers × Hkv × (prior_kv + Q) × head_dim × element_bytes`, plus simultaneous scratch/readback. Report loaded model bytes once. Avoid an additional dense append or charge for the same candidate.
- [ ] Build an independently counted root list containing all new K/V and the selected contiguous output when present. Hold old and new arrays, event and scratch before enqueue. Record submit, enqueue return, synchronization return, availability and decision as separate observations. Call `MlxContext::submit`, then `synchronize()` on the same worker and stream. Require `available` for every expected root before readback or terminal success. Never depend on an immediate availability check being false. Do not call a readback helper that forces evaluation before this assertion.
- [ ] Exercise a missing last V root and a skipped synchronization with test-only controls. Both must withhold success even on fast hardware. Mark an unproven enqueue or synchronization failure as quarantined. The MLX adapter cannot assert context destruction from a no-op drain. If the pinned runtime cannot prove it, return no proof and follow Task 5's containment policy.
- [ ] Use a backend-private test observer on the actual fenced destination. Compare full K/V at every layer with `cpuref::RefPast` from `reference_forward` and `extend_past` on the same chunks. Cross-check selected logits and the locked K/V slices at the prompt frontier and decode. Follow [M1.04](../../../artifacts/M1/M1.04/README.md) with `abs(actual - ref) <= 0.05 + 0.05 * abs(ref)`, finite values and exact greedy agreement for the canonical prompt `[256,259,104,101,108,108,111,257]`. Verify split and full output positions 8 and 9. Exercise cancellation at a controlled post-enqueue barrier and drain without publication. Keep raw IDs confined to synthetic fixtures.
- [ ] Run `run_m203 '^T-(M0-02[.]completion|M1-04[.]golden|M1-05[.]dense|M2-02[.]mlx_registration|M2-03[.]mlx_fence)$'`. Require a real target trace and parity. Commit `feat: [M2.03] fence native dense execution before publication`. This evidence qualifies only the exercised fixture and profile.

### Task 7 — Qualify the transition matrix and publish evidence

**Files** Modify `tests/fault/completion_protocol.cpp`, `tests/integration/{engine_transaction.cpp,mlx_fence.cpp,core_include_audit.cmake}`, `cmake/tests/Portable.cmake`, `.github/workflows/linux-arm64-ci.yml` and [M2.03](../../implementation/detailed/M2-engine-memory.md#m203--completion-adapter-and-transactional-state). Create the package evidence below.

**Interfaces** Add `--trace <path>` to `edgellm_m2_engine_transaction` and `edgellm_m2_mlx_fence`. With only that flag, run the complete matrix for that driver. Use bounded, monotonically sequenced JSONL observations. Store `serial, slot, generation, epoch, phase, cursor_before, cursor_after, leased, resident, pending, disposition, path, time_ns`, per-kind handle counts, submission/fence order and root counts as applicable. Omit prompt contents, token IDs and isolation keys. Fail qualification on dropped observations.

- [ ] Register `T-M2-03.trace` on `edgellm_m2_completion_protocol` with a separate case argument. Start with a faulty replay prefix and prove the validator detects early release, duplicate terminal, charge loss in quarantine and a missing V root. Count observations independently of the device path under test.

```cpp
// test_trace_negative_controls
CHECK(!accepts(early_release) && !accepts(double_terminal));
CHECK(!accepts(lost_charge) && !accepts(missing_value_root));
CHECK(accepts(fenced_abort) && accepts(verified_teardown));
```

- [ ] Run `run_m203 '^T-M2-03[.]trace$'`. Show that the incomplete checker accepts a corrupted trace. Implement the check and rerun. Keep the negative controls active in release builds.
- [ ] Add every new portable translation unit to the audit's real and synthetic inventories. Keep missing-file and accelerator leakage controls. Extend Linux CI with a separate M2.03 inventory and filter on all four presets. Preserve the existing M2.02 count. Compare exact names, fail on missing or skipped tests and reject MLX cases on Linux.
- [ ] Run the following on the corresponding hosts. Require seven portable cases (`protocol`, `plan`, `submission`, `commit`, `engine`, `quarantine`, `trace`) plus `mlx_fence` on Mac. Retain verbose logs, not just CTest totals.

```sh
# Native Linux ARM64
for preset in linux-arm64-debug linux-arm64-release linux-arm64-asan linux-arm64-tsan; do
  cmake --preset "$preset" -DEDGELLM_MLX=OFF &&
    cmake --build --preset "$preset" &&
    ctest --preset "$preset" -N -R '^T-M2-03[.]' &&
    ctest --preset "$preset" --no-tests=error --output-on-failure -V -R '^T-M2-03[.]' &&
    run_m203 '^T-(M0-06[.]|M1-05[.]cursor|M1-06[.]sampler|M2-0[12][.])' || exit 1
done

# Native macOS ARM64, Metal available
for preset in macos-arm64-debug macos-arm64-release; do
  cmake --preset "$preset" -DPython3_EXECUTABLE="$repo/.venv/bin/python" &&
    cmake --build --preset "$preset" &&
    ctest --preset "$preset" -N -R '^T-M2-03[.]' &&
    ctest --preset "$preset" --no-tests=error --output-on-failure -V -R '^T-M2-03[.]' || exit 1
done
ctest --preset macos-arm64-debug --no-tests=error --output-on-failure
```

- [ ] Capture the raw command lines and outputs under `artifacts/M2/M2.03/`. On Mac, run both drivers. On Linux, run only the portable driver and save its file with the target prefix.

```sh
out=artifacts/M2/M2.03/raw
mkdir -p "$out"
build/macos-arm64-debug/edgellm_m2_engine_transaction --trace "$out/mock.jsonl"
build/macos-arm64-debug/edgellm_m2_mlx_fence --trace "$out/mlx-fence.jsonl"
```

| Path under the package | Contents and pass condition |
|---|---|
| `raw/`, `environment.json` | Red assertions, green logs, inventories, audit, separate ASan/UBSan and TSan runs, CI run URL, UTC time, native device, OS, SDK, compiler, presets and seed |
| `transition-faults.csv`, `raw/mock.jsonl` | One row per Task 5 injection with expected/observed phase, status, cursor delta, lease and charge timeline, terminal count and release proof. Zero premature reuse, duplicate terminals or live runtime handles after verified drain. |
| `raw/mlx-fence.jsonl`, `parity.json` | Ordered enqueue, sync, availability, publication or suppression, retirement and release. Per-layer expected/available K/V counts, logits, max errors and greedy match for each path. Keep allocator observations separate from process footprint. |
| `gate-inputs.json`, `gate.json`, `README.md` | Tested revision and evidence revision, commands, lock and raw SHA-256 digests, deviations, reviewer and per-case target/backend/profile rows with `id`, `required_for`, `status`, `evidence[]` and reason. Pin `cmake/dependencies.lock.json`, the gate catalog, both fixture manifests, shards, weights, oracle and build configuration. |

- [ ] Check paths and hashes from the recorded revisions. Follow [M2.02's evidence convention](../../../artifacts/M2/M2.02/README.md) to avoid self-referential metadata. Use `PASS`, `FAIL`, `NOT_RUN`, or justified optional `N/A`. Unavailable hardware is `NOT_RUN`. A required missing run, mismatch or failed invariant prevents package PASS. A passing mock never satisfies the Mac row.
- [ ] Record the verified result and M2.04 handoff in the milestone plan only after review. Commit `test: [M2.03] qualify portable faults and native fence parity`. Leave the full M2 roll-up to milestone exit.
