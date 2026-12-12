# M2.01 request table, owner loop and bounded ingress implementation plan

> **For agentic workers** Use `superpowers:subagent-driven-development` or `superpowers:executing-plans` to implement this plan task by task. Track steps with the checkboxes.

**Goal** Give each accepted request exactly one observable terminal outcome even when ingress is saturated, the reader stalls, or shutdown races a completion.

**Architecture** A short admission transaction binds an external ID, a fixed slot credit and a bounded mailbox. One `std::jthread` owns all lifecycle transitions. Client delivery can finish while the owner still holds an execution lease.

**Tech stack** C++20, CMake 3.25+, CTest, ARM64 macOS and Linux, separate ASan/UBSan and TSan builds.

**Spec** [Issue #18](https://github.com/skg7on/EdgeLLM/issues/18) · [M2.01 work package](../../implementation/detailed/M2-engine-memory.md#m201--request-table-event-loop-and-ingress) · [Outline](../../implementation/high-level/M2-engine-memory.md) · [RFC §§3 and 14](../../design/draft/02-detailed-architecture.md) · [Execution guide](../../implementation/high-level/00-execution-guide.md)

## Global constraints

- RFC §14 takes precedence. Follow [ADR 0004](../../adr/0004-execution-ownership.md) for cursor and lease lifetime and [ADR 0005](../../adr/0005-memory-and-capabilities.md) for accounting.
- One owner, at most one outstanding command across the engine, no per-request threads. Keep MLX, Python, networking and application headers out of `edgellm_core`.
- Use the existing `Result<T>`, `Error`, `StatusCode` and signed 32-bit `TokenId`. Use private constructors, checked factories, RAII and `map`/`and_then` for composed results. Preserve the draft ABI.
- Follow [the repository rules](../../../.claude/rules/), including isolated worktrees, verbatim Apache headers on covered files, and narrow PRs. Use `feat/m2-01-request-lifecycle` for implementation.
- Start with a registered failing assertion. A missing test, compile failure or skipped run cannot demonstrate the intended defect. Save evidence in `artifacts/M2/M2.01/`.
- This is a plan. All test results below are expected outcomes except the explicitly identified baseline.

## Review focus

1. The last free token slot fills before a cancellation. The token stays readable ahead of exactly one terminal (Tasks 1 and 5).
2. A two-token vector reserves megabytes. Its unused capacity cannot bypass byte accounting (Task 3).
3. A deadline and a completion become visible together. The expired request emits nothing new and retains its lease until proof arrives (Tasks 4 and 5).
4. A moved or abandoned handle outlives the engine, or an old cancellation arrives after reuse. Neither can touch a successor (Tasks 2, 5 and 6).
5. A reader is asleep when shutdown starts. It wakes even if an unrelated fence never arrives (Task 6).

---

## Baseline and limits of this package

Runtime owner A. The [catalog](../../../configs/gates/v0.1.json) maps M2.01 to all profiles, target set `mac` (`apple-m5`), prerequisites [M0.06](../../../artifacts/M0/M0.06/gate.json) and [M1.06](../../../artifacts/M1/M1.06/gate.json). Both receipts record `PASS`. The work package also names native Linux ARM64 debug for acceptance. Collect both results with their own provenance. Keep the catalog unchanged.

**Planning baseline, 2026-12-12** — At `f0a7e80`, the macOS ARM64 debug build and all 12 tests selected by the predecessor filter below passed. This includes M0.06, the M1 cursor, M1.06 and the core dependency audit. No T-M2-01 test exists yet. [#80](https://github.com/skg7on/EdgeLLM/issues/80) is closed. The M1.06 digest matches the [M1 rollup](../../../artifacts/M1/gate.json), but M1.07 hashes to `6caaea00…` where that rollup records `02beb7d3…`. Resolve the discrepancy before relying on the whole M1 gate. No native Qwen qualification is inferred here.

Use a **private, explicitly injected scripted step source** to drive the real engine, queue and lifecycle. It accepts one step, can hold it pending, and supplies a value or error with an explicit simulated fence. It cannot be selected by clients as a model. Leave registry and negotiation to M2.02, backend transactions and physical fences to M2.03, the device ledger to M2.04, the full mock and 100k operations to M2.05, and public construction, loading, CLI routing and installed consumer parity to M2.06. No batching, server, prefix sharing, device claims or new ABI values.

## File map

Paths are relative to the worktree. PR #84 split the build modules. There is no `tests/CMakeLists.txt`.

| Action and path | Responsibility |
|---|---|
| Create `include/edgellm/engine.hpp` | Public values, move-only handle, opaque engine and documented concurrency semantics |
| Create `include/edgellm/sampling.hpp`, modify `src/sampling/reference.hpp` | Move only the existing `SamplingOptions` declaration and its comments into the installed tree. Retain the implementation, RNG and sampler in their current locations |
| Create `src/runtime/queue.{hpp,cpp}` | Fixed token ring, terminal cell, ingress credits and client controls |
| Create `src/runtime/request_table.{hpp,cpp}` | Owner-only slots, transition rules, identity and retirement |
| Create `src/runtime/engine.cpp` and `src/runtime/engine_internal.hpp` | Public calls, shared control lifetime, private construction and validated limits |
| Create `src/runtime/event_loop.{hpp,cpp}` | Clock, bounded owner turns, step handoff, wakeups and drain |
| Modify `cmake/PortableTargets.cmake` and `cmake/tests/Portable.cmake` | Add sources to `edgellm_core`, link `Threads::Threads` via `find_package(Threads REQUIRED)` and register portable tests |
| Create `tests/unit/request_lifecycle.cpp`, `tests/integration/engine_queues.cpp`, `tests/unit/engine_fixture.hpp` | Independent state oracle, public API interleavings and controlled clock/step source |
| Create `configs/test_profiles/m2-01.json`, modify `.github/workflows/linux-arm64-ci.yml` | Synthetic limits and seeds, explicit portable test runs |
| Update `docs/implementation/detailed/M2-engine-memory.md` and create `artifacts/M2/M2.01/` during qualification | Actual files, contract decisions, trace, target receipts and open rows |

Reuse `src/model/checked_arith.hpp`, `src/state/sequence_cursor.hpp`, `src/sampling/reference.hpp` and `include/edgellm/types.hpp`. The existing install rule copies `include/` recursively. Test the public header without a `src/` include path. Do not expose internal test factories or backend dependencies through that header.

## Proposed contract for review

These choices settle details left open by #18. Keep them in public comments and pin them in tests.

```cpp
using RequestId = std::uint64_t;
using Deadline = std::chrono::steady_clock::time_point;
struct TokenEvent { RequestId id; TokenId token; std::uint32_t position; };
enum class EndReason { max_tokens, eos, stop, cancelled, deadline,
                       slow_reader, shutdown, failed };
using Event = std::variant<TokenEvent, TerminalEvent>;

// RequestSpec
static Result<RequestSpec> from(std::vector<TokenId> prompt,
    std::uint32_t max_new_tokens, SamplingOptions sampling,
    std::uint64_t isolation_domain, Deadline deadline, std::uint64_t seed = 0);

// RequestHandle
RequestId id() const noexcept;

// Engine
Result<RequestHandle> submit(RequestSpec request);
Result<Event> poll(RequestHandle& handle, std::chrono::milliseconds timeout);
void cancel(RequestId id) noexcept;
Result<void> shutdown(std::chrono::milliseconds timeout);
```

- `RequestSpec::from` takes ownership. Reject empty input under the M1 reject policy, negatives and history count overflow. Admission validates vocabulary, configured limits and loaded context. Preserve the domain and seed. Treat `Deadline::max()` as no deadline. An already expired valid submission with capacity is accepted and expires before dispatch.
- `TerminalEvent` exposes `id()`, `reason()` and `status()`. Named factories enforce the mapping below. Avoid allocating strings or pushing a control message on the terminal path. Token position is zero-based in the complete history, so the first position equals prompt length.
- Each handle has one consumer. Moving transfers that obligation, move assignment detaches the previous reader, moved-from `id()` is zero. Do not destroy or move the same object concurrently with a call on it. Distinct handles can poll concurrently with submissions, cancellations and shutdown.
- `poll` returns token events FIFO, then the terminal exactly once. Later polls and foreign or moved-from handles return `invalid_argument`. Zero timeout tries once, negative timeout is invalid, large durations saturate safely. A waiting timeout yields a failed `Result` with `timeout` and leaves the request intact. Request failure is a successful `Result<Event>` containing a terminal.
- `cancel` is allocation-free, idempotent and harmless for unknown, zero, stale or ended IDs. Stop accepting under the same lock as enqueue. After closure `submit` returns `cancelled`. Shutdown can be repeated, including after `timeout`.
- Publish once even for detached clients. A detached mailbox has no consumer, so account for its terminal in the owner trace before discarding unread data. An attached reader may drain after shutdown while the engine exists. Destruction of a surviving handle is safe after engine destruction.

| Outcome | Lifecycle after safe drain | Terminal status |
|---|---|---|
| Length including zero, EOS, stop | Finished | `ok` |
| Explicit cancel, detach, shutdown | Cancelled | `cancelled` |
| Expired at `now >= deadline` | Cancelled | `deadline_exceeded` |
| Next emitted token would overflow | Cancelled | `backpressure` with `slow_reader` |
| Proven execution failure | Failed | Preserve typed failure |

### Common red and green loop

Run in the implementation worktree. On macOS set `ROOT` to the checkout containing the locked `.venv`. On native Linux use the Linux lines instead. Run exactly one configure branch.

```sh
if [ "$(uname -s)" = Darwin ]; then
  ROOT=/Users/skg7on/Workspace/Projects/EdgeLLM
  preset=macos-arm64-debug
  cmake --preset "$preset" -DPython3_EXECUTABLE="$ROOT/.venv/bin/python"
else
  preset=linux-arm64-debug
  cmake --preset "$preset" -DEDGELLM_MLX=OFF
fi
```

```sh
check_m201() {
  cmake --build --preset "$preset" &&
    ctest --preset "$preset" --no-tests=error --output-on-failure -R "$1"
}
predecessors='^T-M0-06[.]|^T-M1-05[.]cursor$|^T-M1-06[.]|^T-M0-01[.]core_audit$'
unit='^T-M2-01[.]lifecycle$'
queues='^T-M2-01[.]queues$'
package='^T-M2-01[.]'
check_m201 "$predecessors"
```

Use `CHECK` from `tests/unit/test_support.hpp`. Check `Result` before accessing either arm. Return nonzero on any recorded failure. Assertions below describe fixture observations, with explicit values for the independent oracle. Collect worker observations first and assert on the driver thread because the existing failure counter is unsynchronized. After each task passes, stage only that task's paths, run `git diff --cached --check` and commit with the given subject.

## Task 1 — Reserve the terminal before issuing an ID

**Files** Public headers, sampling header, queue files, both portable CMake modules and `tests/unit/request_lifecycle.cpp`.

**Interfaces** `Mailbox::from(std::uint32_t capacity) -> Result<Mailbox>`, `try_push(TokenEvent) -> bool`, `finish(TerminalEvent) -> bool` and `try_pop() -> Result<Event>`. Keep the ring movable and the synchronization in its enclosing control block. A live empty mailbox reports `timeout`.

- [ ] Register the first named case and write `full_ring_keeps_first_terminal`. Start with a minimal compilable queue that tries to share its last token cell with the terminal.

```cmake
edgellm_add_fixture_test(edgellm_m2_lifecycle T-M2-01.lifecycle
  tests/unit/request_lifecycle.cpp edgellm_core unit 60)
```

```cpp
CHECK(box.try_push(TokenEvent{7, 41, 5}));
CHECK(box.finish(TerminalEvent::cancelled(7)));
CHECK(!box.finish(TerminalEvent::deadline(7)));
CHECK(!box.try_push(TokenEvent{7, 42, 6}));
// Pop three times and check the decoded observations in order.
CHECK(first_token == 41 && first_position == 5);
CHECK(terminal_id == 7 && terminal_status == StatusCode::cancelled);
CHECK(third_error == StatusCode::invalid_argument);
```

- [ ] Run `check_m201 "$unit"`. Save the failure at the first `finish` on a full ring. Confirm CTest executed one test.
- [ ] Implement the public value declarations and separate fixed terminal storage. Use an explicit open, terminal-ready, consumed state so popping cannot reopen the stream. Reject zero capacity. Test ring wrap and independent capacity with two cells.
- [ ] Move the sampling declaration once. Compile a translation unit including only `<edgellm/engine.hpp>` with `c++ -std=c++20 -Iinclude -fsyntax-only` and the file path. Assert the handle is noncopyable and nothrow movable. Keep engine construction private to `EngineAccess` until M2.06. Implement `RequestSpec::from` here and reject malformed input before admission. Add the bounded mailbox poll and handle move/detach foundations with the first real handle in Task 3. Task 5 exercises them against racing owner actions.
- [ ] Run `check_m201 "$unit" && check_m201 "$predecessors"`. Expect the token, the original terminal and no duplicate. Commit `feat: [M2.01] reserve terminal delivery in bounded mailboxes`.

## Task 2 — Make lifecycle and reuse decisions explicit

**Files** Request table files, `cmake/PortableTargets.cmake` and `tests/unit/request_lifecycle.cpp`.

**Interfaces** `RequestKey{std::uint32_t slot, generation}` matches `ellm_request_key`. `RequestTable::apply(RequestKey, Action) -> Result<Effects>` returns any single publication, dispatch or release effect. `RequestTable::try_recycle(RequestKey) -> Result<bool>` reports whether a slot became available. `Action` is a closed variant carrying the epoch and disposition where needed.

- [ ] Write `all_state_action_pairs` using the table below as independent test data. Iterate every state against every action, expanding grouped rows. Unlisted pairs must return `internal_invariant` without mutation. Invalid slot or generation returns `invalid_argument`. Test stale keys before indexing.
- [ ] Run `check_m201 "$unit"` against a minimal reducer. Expect a mismatch for cancellation with a live lease or rejection of a legal transition.
- [ ] Implement the owner-only reducer. Keep the first terminal decision separate from the physical phase. In Draining the chosen cancellation is already visible, the matching fence only releases the lease and finalizes the phase.

| Starting phase | Action | Next phase and effect |
|---|---|---|
| Queued | admit / zero output | Runnable / Finished with length and no submission |
| Runnable | dispatch / preempt | InFlight with one new epoch and lease / Preempted with retained history |
| Preempted | replay | Queued on owner-local ready storage, no new external admission |
| InFlight | matching fenced progress / last step | Runnable / Finished, publish only the validated delta |
| InFlight | matching fenced error | Failed, publish error once |
| Queued, Runnable, Preempted | cancel, detach, shutdown, deadline | Cancelled, publish reason once |
| InFlight | cancel, detach, shutdown, deadline | Draining, publish reason once and suppress future output |
| InFlight | fenced output overflow | Cancelled with slow-reader reason, suppress proposed delta |
| Draining | matching fence, success or error | Cancelled, release without another terminal |
| Draining, Finished, Failed, Cancelled | repeated controls or terminal notification | Unchanged, no publication |

- [ ] Add `reuse_requires_both_releases`. Pin an old key in a one-slot table. Exercise both orders of client release and fence arrival. Keep controls and queued references pinned until removed. Only the owner can return a credit. Ignore duplicate **resolved** fences without applying them to another epoch. Reject mismatched live identities without releasing anything.

```cpp
CHECK(!recycled_after_first_release);
CHECK(recycled_after_second_release);
CHECK(next.slot == old.slot && next.generation == old.generation + 1);
CHECK(stale_key_error == StatusCode::invalid_argument);
CHECK(replacement_terminal_count == 0);
```

- [ ] Start generations at one. Inject `UINT32_MAX - 1`, use the last generation once, then permanently retire that slot. Never wrap to zero. Check a second healthy slot still works. For the last 64-bit epoch fail before wrap with `resource_exhausted` and no new work.
- [ ] Run `check_m201 "$unit"`. Require the complete matrix, including deadlines in every phase and both retirement orders. Commit `feat: [M2.01] guard request transitions and slot reuse`.

## Task 3 — Bound admission and make rejection atomic

**Files** Queue files, `src/runtime/engine_internal.hpp`, `src/runtime/engine.cpp`, `cmake/PortableTargets.cmake`, `tests/unit/request_lifecycle.cpp` and `configs/test_profiles/m2-01.json`. Link the fixture to JSON with `edgellm_use_json(edgellm_m2_lifecycle)` in `cmake/tests/Portable.cmake`.

**Interfaces** `Limits::from(RawLimits) -> Result<Limits>` validates the profile. `Ingress::accept(RequestSpec) -> Result<RequestHandle>` reserves client resources under its mutex. `Ingress::take() -> std::optional<Accepted>` transfers a queued record to the owner. `Accepted` owns the validated sequence, reserved history and mailbox credit. The public `Engine::submit` delegates to this path.

- [ ] Write `admission_is_all_or_nothing`. Use the following base fixture. Change one dimension per subcase to identify the rejecting bound.

```json
{
  "slots": 3, "ingress_count": 2, "ingress_bytes": 16,
  "mailbox_tokens": 1, "max_prompt_tokens": 5, "max_prompt_bytes": 20,
  "max_new_tokens": 4, "context": 8, "vocab_size": 64,
  "seed": 1801
}
```

- [ ] Hold dequeue. Admit two prompts of two IDs each. Raise only the count cap to three and verify a third one-ID prompt fails on bytes. Separately raise only bytes to 32 and verify count rejection. With a 12-byte cap accept two IDs plus one ID exactly. Check repeated rejection and injected mailbox/history allocation failure against the entire before snapshot.

```cpp
CHECK(queued_count == 2 && queued_bytes == 16);
CHECK(full_status == StatusCode::backpressure);
CHECK(after_rejection == before_rejection);
CHECK(after_take_count == 1 && after_take_bytes == 8);
CHECK(cancel_cells <= slots && outstanding_handles <= slots);
```

- [ ] Run `check_m201 "$unit"`. A count-only implementation must fail the byte-only case.
- [ ] Validate positive capacities, index widths, all pool products and conversions before allocation with `detail::checked_add` and `detail::checked_mul`. Reject impossible limits. Compare prompt length to vocabulary-independent caps before walking IDs. Require `0 <= token < vocab_size` and `prompt_len <= context`. For nonzero output require `max_new_tokens - 1 <= context - prompt_len`, matching `apps/cli/main.cpp`. Separately ensure the full retained history fits `uint32_t`. Check lengths 5+4 and 5+5 at context 8 with relaxed byte and generation caps. Zero output still validates the prompt.
- [ ] Define queued bytes as retained prompt storage, `capacity() * sizeof(TokenId)`. Normalize oversized caller capacity to owned bounded storage before acceptance and charge actual retained capacity. Reject excess capacity if still too large. Test a size-two vector with capacity 4096. Bound simultaneous staging by acquiring a free credit before copying. Release caller storage outside the queue lock. Include fixed descriptors, token rings, terminal cells, generated history and slot metadata separately in the storage bound.
- [ ] Preallocate the control array and FIFO. Bound per-slot prompt and generated capacity by the checked limits. Reserve generated storage before acceptance. A dequeue transfers the prompt to `Sequence` and removes exactly its ingress charge. Retained prompt and history remain within the live-slot bound. Verify these bounds at every turn.

```text
queued_count <= ingress_count
queued_bytes == sum(queued prompt capacities in bytes) <= ingress_bytes
queued + active + terminal_pinned + free + retired == slots
retained prompt storage <= slots * max_prompt_bytes
generated token storage <= slots * max_new_tokens * sizeof(TokenId)
token cells == slots * mailbox_tokens, terminal cells == slots
```

- [ ] Keep admission credits separate from owner state. Under the ingress mutex check closure, limits, free credit and available bytes, prepare all fallible storage, then assign ID, bind cancellation cell and append as one nonthrowing transaction. Return temporary pressure as `backpressure`, invalid inputs as `invalid_argument`, permanent exhaustion or allocation failure as `resource_exhausted`. Roll back every reservation on failure. Never publish a partial handle.
- [ ] Use a process-wide monotonic nonzero 64-bit ID source with a checked atomic increment and an injectable private counter for tests. Reserve `UINT64_MAX` as exhausted. From `UINT64_MAX - 1` accept one and reject the next without changing credits. Prove two engines cannot alias IDs. Scan the bounded control array for cancellation without allocating an unbounded ID map.
- [ ] Run `check_m201 "$unit"`. Verify high-water marks, count/byte restoration, context edge cases, stale cancellation after reuse and exhaustion. Commit `feat: [M2.01] bound ingress by slots and retained bytes`.

## Task 4 — Drive the public API from one owner

**Files** Engine and event loop files, queue and request table files, both portable CMake modules, `tests/unit/engine_fixture.hpp` and `tests/integration/engine_queues.cpp`.

**Interfaces** Private `EngineAccess::start(Limits, std::shared_ptr<Clock>, std::unique_ptr<StepSource>) -> Result<std::unique_ptr<Engine>>` binds the loaded fixture profile. `Clock::now() -> Deadline`, `StepSource::start(StepTicket) -> Result<void>` and `EventLoop::turn(Deadline) -> bool` support real and manual time. A ticket owns key, epoch, prior KV, query count and emission policy. Only a proven no-work rejection can return a failed start. A bounded return cell accepts one `StepResult` for that ticket.

- [ ] Register the integration test and add `saturated_cancel_and_deadline`. Link the fixture to the same JSON helper as Task 3. Use test barriers to pause the owner **outside** the ingress mutex. Start the real thread, wait for a turn acknowledgment and bound every barrier wait with a diagnostic watchdog.

```cmake
edgellm_add_fixture_test(edgellm_m2_queues T-M2-01.queues
  tests/integration/engine_queues.cpp edgellm_core integration 60)
edgellm_use_json(edgellm_m2_queues)
```

| Virtual time | Driver action | Expected observation |
|---|---|---|
| 0 ms | Submit A with prompt length 2, max new 3, deadline 10 ms | Accepted and dispatched |
| 1 ms | Fence A with token 41, hold the next step pending | One unread token at position 2, one lease |
| 2 ms | Pause owner. Submit B and C, two IDs each, deadlines 5 and 20 ms | Two ingress records, 16 bytes, all three credits bound |
| 3 ms | Attempt D, cancel A twice, leave A unread | D rejected without ID, one sticky cancellation for A |
| 5 ms | Advance clock and resume owner | B expires before dispatch, A enters Draining, C cannot dispatch yet |
| 10 ms | Advance across A's deadline and drain A | Token 41, cancelled terminal, exhausted stream. A still leased |
| 11 ms | Supply A's fence with a candidate token | No extra output, lease released, C starts |
| 12 ms | Complete C with EOS and poll B and C | B has deadline terminal, C has EOS terminal, each once |

- [ ] Implement the smallest runnable seam using Task 3 admission, private startup, basic FIFO polling, scripted completion, and safe scope-exit cleanup. Hold the second ticket until explicitly released. Leave cancellation through saturated ingress as the first failing assertion. Ensure cleanup releases scripted waits even on assertion failure.
- [ ] Run `check_m201 "$queues"`. Expect the missing control path to lose cancellation or schedule B. Use a bounded diagnostic failure instead of hanging.
- [ ] Implement shared controls with one mutex for ingress, cancellation bits, mailbox operations and wake predicates. The owner alone mutates the request table. Producer threads change only queue/control state. Wait operations release the mutex. Never hold it across a step source call, cursor preparation, thread join or test barrier.
- [ ] Use an owner condition variable and per-mailbox poll notifications. Set sticky work flags under the mutex before notification. Check predicates in a loop. Inspect existing ready work before sleeping. With steady time wait until the nearest unresolved deadline, or indefinitely if none. With manual time advance under the same synchronization, mark clock change and wake explicitly. Use monotonic real time for caller wait budgets. Never busy-loop on a full mailbox, a pending fence or an already expired Draining request.
- [ ] Each turn snapshots at most one bounded ingress batch. Visit controls on existing and newly accepted records before dispatch. At the decision point keep any chosen terminal, otherwise prioritize shutdown, detach/cancel, expired deadline, then completion. Traverse equal-time records in slot order and dispatch runnable work FIFO. Consume a matching fence even when its output loses. Recheck controls and sampled time under the mutex just before publishing or claiming a dispatch. Record that claim before releasing the mutex for the source call.
- [ ] Repeat the script with an earlier deadline inserted while idle, a clock tick just before sleep, a spurious wake, and an exact deadline/completion tie. Verify zero extra dispatches, no missed wake and progress without new ingress. Check owner thread identity and at most one outstanding ticket.
- [ ] Wire the basic release and publish paths now so the timeline can finish. Include a minimal blocking drain for fixture teardown. Task 5 adds pressure and replay behavior. Task 6 adds timed public shutdown and races.
- [ ] Run `check_m201 "$package"` and require both cases green. Commit `feat: [M2.01] serialize requests on a wakeable owner loop`.

## Task 5 — Keep output, replay and client lifetime consistent

**Files** Engine, queue, event loop and request table files, both test sources and the engine fixture.

**Interfaces** `RequestHandle` holds a private move-only reader credit and a lifetime-safe reference to controls, never a pointer into the owner table. `StepResult` carries key, epoch, processed count, simulated fence disposition and a candidate token or typed error. Consume `Sequence::prepare_commit(const CompletedStep&)` and `Sequence::invalidate_kv(std::uint32_t)`.

- [ ] Add `slow_reader_keeps_prefix`. Let A fill its only cell, then complete another token without a poll or cancel. Let B finish independently. Check the first token and one `slow_reader` terminal. Add the separate case where the first token reaches the output limit and fits the last cell. It must precede a successful length terminal.
- [ ] Run `check_m201 "$queues"`. Expect the second candidate to overwrite output or advance history without an available cell.
- [ ] Match key, epoch, prior cursor and processed count. Prepare the cursor and candidate off the live state. Under the publication lock check cancellation, deadline and capacity again. If full, discard the candidate and end that reader. Otherwise publish cursor, append to pre-reserved history and queue the token in one no-fail section. Advance only the request's own RNG on committed sampling. Record a terminal in its independent cell as needed.
- [ ] Preserve M1 semantics. EOS emits no token. Stop includes its completing token and wins over length. Zero output makes zero source calls. `Sequence` rejects `terminal && emitted_token`, so publish the last emitted step as nonterminal at the cursor level and finish the **request** in the same turn. Never dispatch it again. No new tokenizer or stop-string processing is required in this slice.
- [ ] Add `replay_preserves_frontier` with a five-token prompt, raising ingress bytes to 20. Process chunks 2/2/1, emit once, preempt at a fenced boundary, call `invalidate_kv(0)`, then replay 2/2/2. Check the two intermediate steps do not sample. Only the new frontier may emit.

```cpp
CHECK(first.committed_kv == 5 && first.history_len == 6 && first.emitted == 1);
CHECK(rewind.committed_kv == 0 && rewind.history_len == 6 && rewind.emitted == 1);
CHECK(next.committed_kv == 6 && next.history_len == 7 && next.emitted == 2);
CHECK((positions == std::vector<std::uint32_t>{5, 6}));
CHECK(overflow_after.emitted == overflow_before.emitted);
```

- [ ] Implement predicate-based `poll` and reader release on terminal consumption or detach. Release mailbox references only when no active poll or handle can access that mailbox. A consumed handle may retain the immutable ID and a local exhausted marker. Dropping a live handle marks detach and cancel under the mutex. Never require polling to drain a detached request. A live unread terminal pins a credit, so exhaustion produces bounded backpressure.
- [ ] Exercise timeout then successful poll, a foreign engine, a moved-from handle, move assignment over a live reader, drop before dequeue and drop during pending work. Test last reader before fence and fence before last reader through the real API. After reuse deliver the old ID, key and resolved ticket independently. Assert the replacement cursor, lease and mailbox are unchanged.
- [ ] Run `check_m201 "$package" && check_m201 "$predecessors"`. Expect exactly one terminal per accepted ID and no duplicated positions. Commit `feat: [M2.01] preserve output across replay and reader detach`.

## Task 6 — Drain safely and prove repeatability

**Files** Engine, queue and event loop files, integration test, fixture, profile and Linux workflow.

**Interfaces** `Engine::shutdown(std::chrono::milliseconds) -> Result<void>` separates admission closure, logical completion and owner exit. The fixture records canonical actions, snapshots and normalized transitions without retaining production history.

- [ ] Add `blocked_poll_shutdown` with a poller known to be waiting, one queued request, one unfenced request and a reader with an unread token. Use four slots and advance the reader with the unread token to a successful length terminal before holding the next request in flight. Coordinate with a latch at the wait predicate. Race two callers of shutdown and a producer against closure. Capture results on their own threads.

```cpp
CHECK(first_shutdown_status == StatusCode::timeout);
CHECK(blocked_reader_reason == EndReason::shutdown);
CHECK(live_leases_before_fence == 1);
CHECK(post_close_submit_status == StatusCode::cancelled);
CHECK(retry_succeeded && repeated_shutdown_succeeded);
CHECK(leases_after_drain == 0 && join_count == 1);
```

- [ ] Run `check_m201 "$queues"`. Expect a stranded poller, premature success, or a lease count mismatch before implementing drain.
- [ ] Close ingress and wake the owner atomically. Include every submission that won the lock before closure. Publish any missing shutdown terminals, wake readers and preserve unread prefixes. Wait for owner completion using one absolute timeout budget. No join under the control mutex. On timeout keep the owner, tickets and controls alive. On success join once with serialized join ownership. Allow repeat callers to observe success. Never wait on an idle client's decision to read.
- [ ] Document that callers retain the engine after a timed-out drain. Destruction requests shutdown and waits for safe drain, with no detached thread or release of unproven work. Test a delayed simulated fence from an independent driver and a handle destroyed after the engine. Keep verified context destruction and fatal-device policy in M2.03/M2.06.
- [ ] Add `replay_seed_1801`. Use a fixed `std::mt19937_64` seed, explicit modulo selection and 256 actions over submit, poll, cancel, detach, tick, preempt, fence and shutdown. Start from the forced saturation prefix. Generate legal actions from a reference model, shut down at the end and deliver remaining fences. Run twice with fresh controls, injected IDs, clock and source. Wait for acknowledged owner turns between actions. Compare exact normalized transitions and terminal reasons, excluding wall-clock timing and host thread IDs.
- [ ] Add `submit_cancel_race` outside deterministic replay. Race producers, duplicate cancellers, a single consumer per handle and shutdown using barriers. Transfer IDs only through synchronized handoff. Check all valid orderings by invariants. Use a bounded test timeout and print the failing seed and shortest observed failing prefix.

```cpp
CHECK(run1.transitions == run2.transitions);
CHECK(accepted == delivered_terminals + detached_terminals);
CHECK(rejected_with_handle == 0 && duplicate_terminals == 0);
CHECK(peak_cancel_cells <= slots && peak_tickets <= 1);
CHECK(final_queued_bytes == 0 && final_leases == 0);
```

- [ ] In `.github/workflows/linux-arm64-ci.yml` add a separate `ctest` invocation inside the existing four-preset loop. Preserve the current M0 and M1 filters. Use `-R '^T-M2-01[.]' --no-tests=error --output-on-failure` and `tee "artifacts/ci/$preset-m2-01.log"` with pipe failure propagation. Confirm both cases are present in each log.
- [ ] Run `check_m201 "$package"` and `ctest --preset "$preset" --no-tests=error --output-on-failure -R "$queues" --repeat until-fail:20`. Expect 20 successes. Commit `test: [M2.01] cover shutdown races and deterministic replay` with the shutdown implementation split into `feat: [M2.01] drain the owner without losing terminal events` when its tests first pass.

## Task 7 — Qualify the package and hand off the lease contract

**Files** `docs/implementation/detailed/M2-engine-memory.md` and `artifacts/M2/M2.01/`. Use the same implementation SHA for the tests and trace. Record a subsequent evidence-only commit separately.

- [ ] In a clean implementation worktree run the common configure loop for each native host. Record `git rev-parse HEAD`, `git status --short`, UTC timestamp, OS, architecture, CPU, compiler, SDK, CMake, generator and preset cache options. Hash `cmake/dependencies.lock.json`, `configs/gates/v0.1.json`, the fixture profile and both predecessor receipts.
- [ ] Run the following checks. Capture stdout, stderr and exit status with pipe failure propagation. On macOS use the root virtual environment. Run the full debug suite in a Metal-capable session. Preserve the original red failure separately.

```sh
check_m201 "$predecessors" && check_m201 "$package"
ctest --preset "$preset" --no-tests=error -V -R "$package"

# macOS only
ctest --preset macos-arm64-debug --no-tests=error --output-on-failure
"$ROOT/.venv/bin/python" -I tools/gates/validate.py catalog --catalog configs/gates/v0.1.json

# Native ARM64 Linux only
for preset in linux-arm64-debug linux-arm64-release linux-arm64-asan linux-arm64-tsan
do
  cmake --preset "$preset" -DEDGELLM_MLX=OFF || exit 1
  check_m201 "$package" || exit 1
done
```

- [ ] In Tasks 2–6, have the fixture executables emit the following machine-readable records when `EDGELLM_M201_EVIDENCE_DIR` points to a fresh per-run directory. Keep production logging bounded. Rerun the verbose package command with that variable exported, then compare two independent replay files byte for byte with `cmp`.

| Evidence under `artifacts/M2/M2.01/` | Required content |
|---|---|
| `README.md`, `environment.json`, `commands.log` | Tested revision, commands, environment, locks, seed, date, target, deviations and links to raw runs |
| `red.log`, `macos-arm64-debug.log`, `linux-arm64-{debug,release,asan,tsan}.log` | Named failing assertion, both green tests on each executed target, sample counts, sanitizer diagnostics and CI run URL |
| `transitions.csv` | Every source/action pair, expected and observed state, error, terminal delta and lease delta |
| `watermarks.json` | Limits, peaks and final values for bytes, count, credits, token and terminal cells, controls and leases |
| `actions-1801.jsonl`, `replay-1801.jsonl`, `race.json` | Synthetic operations, sequence number, virtual time, opaque ordinal, slot, generation, epoch, cursor before/after, disposition and totals. Omit prompt text, token values and raw domain keys |
| `gate.json` | Package, revision, target, test IDs, required profiles, status, evidence paths and hashes, reasons and decision |

- [ ] Verify each positive receipt resolves to a real file and matching digest. From the evidence directory generate `SHA256SUMS` over the named logs, JSON, JSONL and CSV files using `shasum -a 256` and check with `shasum -a 256 -c SHA256SUMS`. As a negative control remove a log from a temporary copy and require the evidence check to fail. Restore the copy and verify the complete set. A catalog pass alone only validates the catalog.
- [ ] Use `PASS`, `FAIL`, `NOT_RUN` and optional `N/A` with reasons. Mark unavailable target evidence `NOT_RUN`. A missing mandatory run keeps the package open. Require zero sanitizer findings, matching replay, complete transition coverage, bounded peaks and no live leases after controlled drain. Keep real device work out of simulated results.
- [ ] Update the work package with actual paths, documented outcomes and the M2.03 handoff. Ask the backend owner to review the ticket, terminal and lease boundaries. Any change to an architectural contract requires an ADR and corresponding capability matrix and dependent plan updates.
- [ ] Run `git diff --cached --check` after staging the report and evidence. Commit `docs: [M2.01] record request lifecycle qualification`. Leave the M2 rollup for the milestone gate.

## Issue #18 review checklist

| Acceptance question | Proof required before closing |
|---|---|
| Does a full ingress plus a full one-token mailbox hide cancellation or deadlines? | Task 4 scripted timeline, Task 5 stalled reader and ordered poll logs |
| Does every accepted ID have exactly one terminal, including during shutdown? | Task 1 first-wins test, Task 6 blocked-reader and race accounting, separate detach totals |
| Can a request exceed a count or byte cap? | Task 3 independent boundary, rollback, overflow and oversized-capacity tests with watermarks |
| Can the same inputs replay differently? | Task 6 fresh-run comparison and Task 7 saved action/transition files |
| Can a stale ID, generation wrap or delayed release harm a replacement? | Tasks 2, 3 and 5, including both release orders and permanently retired slots |

For review, land Tasks 1–3 together as bounded request storage, Tasks 4–6 as the working threaded API with its tests, then Task 7 as qualification evidence. Keep intermediate seams on the implementation branch until the corresponding tests pass. Link #18 on each PR and reserve closure for the reviewed evidence.
