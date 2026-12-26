# M2.03 Fence-backed execution closure implementation plan

> **For agentic workers** Use `superpowers:subagent-driven-development` or `superpowers:executing-plans` to implement this plan task by task. Track the steps with the checkboxes.

**Goal** Close [issue #20](https://github.com/skg7on/EdgeLLM/issues/20) by keeping the entire dense step alive until safe release and proving that each request publishes at most one terminal and each native command retires against its own fence.

**Architecture** Preserve the logical owner, one device worker and private candidate introduced by [PR #96](https://github.com/skg7on/EdgeLLM/pull/96). Keep the immutable batch and full reservation with their current owners through quarantine. Test request lifetime separately from command lifetime, then use the same validator on injected faults and real traces.

**Tech stack** C++20, draft backend ABI 1.1, CMake/CTest, Apple silicon with MLX 0.30.5 and Metal, native Linux ARM64 with CPU reference and mock.

**Spec** [Owner's acceptance details](https://github.com/skg7on/EdgeLLM/issues/20#issuecomment-7669908202) · [M2.03](../../implementation/detailed/M2-engine-memory.md#m203--completion-adapter-and-transactional-state) · [Fault matrix requirements](../../implementation/high-level/M2-engine-memory.md) · [RFC §14](../../design/draft/02-detailed-architecture.md#14-rfc-02-implementation-contracts-normative-design) · [Original seven-task plan](2026-12-13-m2-03-fence-backed-execution.md)

## Global constraints

- Follow RFC §§14.1–14.4 and 14.6–14.7, [ADR 0002](../../adr/0002-mlx-api.md), [ADR 0004 §§3–4](../../adr/0004-execution-ownership.md) and [ADR 0005](../../adr/0005-memory-and-capabilities.md). Dense batch 1, one prepared plan and one command in flight.
- Only the logical owner changes request state, credit and publication. Only the device worker calls the backend or closes handles. Never hold a mailbox, table, ingress, control or accounting lock across a worker wait.
- Keep the negotiated `ELLM_FEATURE_TRANSACTION`, existing C layouts and MLX-private targets. Use checked factories, move-only RAII and typed `Result<T>` composition. Keep Python in offline tooling. Omit prompts, token IDs and raw isolation keys from ordinary traces.
- Follow [the repository rules](../../../.claude/rules/) in a fresh `.claude/worktrees/` checkout on `fix/m2-03-quarantine-lifetime`. Preserve the exact license headers. Use release-active `CHECK`, deterministic barriers and bounded test waits. Run `git diff --cached --check` before each narrow commit.
- Keep the shared ledger and pressure policy in M2.04, 100,000-operation replay in M2.05, installed engine and Qwen checks in M2.06, batching in M3 and performance claims in M5. No ABI freeze or capability expansion.

## Review focus

| Condition | Expected outcome | Task |
|---|---|---|
| A submit may have transferred, but its event is lost | The plan's actual item, token and position buffers survive failed teardown and forced destruction. | 1 |
| The budget refuses an already staged batch | Release its metadata before the next claim, with no device reserve or submit. | 1 |
| Device loss follows a successful prefill | Retain old and new KV, temporary peak, margin and writer ownership. Never repeat streamed output. | 2 |
| A request emits a second terminal under a new epoch | Reject it even if the new range is contiguous. Allow a new slot generation. | 3 |
| A native row cites another submission or an early cancel is followed by a commit | Reject the trace even when the sequence numbers increase. | 4 |

---

## What is already implemented

The issue body still says `planned`. Its December 13 comment describes `691de77`. [PR #96](https://github.com/skg7on/EdgeLLM/pull/96) merged at [`3ac6c03`](https://github.com/skg7on/EdgeLLM/commit/3ac6c03f83bbe632f9123ec5e333e2e49aa0eff7) and explicitly left #20 open. The [recorded gate](../../../artifacts/M2/M2.03/gate.json) is `PASS` for tested code `f5fa104`, raw evidence `65985e9` and owner review recorded at `ee3c6f0`. Preserve that history. Use the following map to review the existing implementation and scope the remaining changes.

| Issue requirement | Existing implementation and positive controls | Follow-up |
|---|---|---|
| Own the batch and private range, then unwind proven rejection | [ExecutionPlan](../../../src/execution/plan.cpp), [CheckedBatch](../../../src/execution/descriptors.cpp), [StepReservation](../../../src/execution/reservation.cpp), [transaction submit](../../../src/execution/completion.cpp). `T-M2-03.plan` and `.submission` check owned inputs and private mock/CPU destinations. | Tasks 1–2 cover the lifetime of the storage and grant across owner/worker handoffs. |
| Cancel or time out while the device still owns a write | [Protocol](../../../tests/fault/completion_protocol.cpp) and [engine](../../../tests/integration/engine_transaction.cpp) cover accept → control → two real poll timeouts → fence. The terminal may arrive early. Require one lease, unchanged charge and zero new tokens before proof, then zero leases, one release and one terminal. | Retain these tests for cancel, repeated cancel, deadline, detach and shutdown. Task 3 checks the evidence across epochs. |
| Validate generation, epoch, cursor, count and disposition before publication | [SequenceState::apply_completion](../../../src/state/sequence_state.cpp) and [commit tests](../../../tests/unit/transaction_commit.cpp) exercise cursor, history, RNG, mailbox capacity and the final control check. A matching fence with a bad payload aborts that step. A resolved duplicate cannot release a successor. | Keep `PreparedPublication::publish() && noexcept` as the only publication path. Test physical identity failures separately from payload errors. |
| Stop admission on uncertainty and prove teardown | [DeviceWorker](../../../src/execution/device_worker.cpp) and [engine](../../../src/runtime/engine.cpp) retain physical handles, drain controls and refuse new submissions. `.quarantine` covers lost events, device loss, partial writes and teardown retry. | Tasks 1–2 address resources that handle counts and resident-only checks cannot prove. |
| Materialize outputs and every K/V root, then demonstrate parity | [DenseEvent](../../../backends/mlx/runtime/events.cpp) and [native test](../../../tests/integration/mlx_fence.cpp) exercise the same-stream fence, CPU/oracle comparisons, cancellation and two missing-proof controls. | Tasks 4–5 bind the evidence to each step and rerun on Metal. |

### Planning checks on 2026-12-20

- At `3ac6c03` the runtime, backends, headers, tests and fixtures match `f5fa104`. The Linux presets and platform checks changed. [Linux ARM64 CI on the merge](https://github.com/skg7on/EdgeLLM/actions/runs/50598245435) passed, including the dedicated M2.03 step.
- A clean macOS ARM64 debug build passed **8/8** focused and **18/18** predecessor cases with Metal access. The initial sandboxed MLX process aborted at device discovery. The successful run used a Metal-capable session. The release and Linux results in the [original evidence index](../../../artifacts/M2/M2.03/README.md) belong to their recorded revisions.
- Verified the [manifest](../../../artifacts/M2/M2.03/gate-inputs.json) against 21 inputs at the code revision, 56 raw files at the evidence revision and five hashed metadata files at the merge. The validator accepted the original Mac mock, Linux mock and MLX traces (128, 128 and 28 records). The fault CSV has 59 rows.
- **Source review** identified the ownership gaps in Tasks 1–2. No invalid memory access or incorrect device output was observed. **Local mutation tests** reproduced the validator gaps in Tasks 3–4 using copies in the build directory. The committed traces were unchanged.

## Test loop

Start from the implementation worktree. Reuse the [locked Python environment](../../building.md#mlx-lm-tests-and-benchmarks) on Mac. Use the same functions for the red and green runs. A compile error, zero selections or a skipped required case cannot establish the expected failure or success.

```sh
configure_m203() {
  case "$1" in
    macos-arm64-*)
      repo=$(git worktree list --porcelain | sed -n '1s/^worktree //p')
      cmake --preset "$1" -DPython3_EXECUTABLE="$repo/.venv/bin/python" ;;
    linux-arm64-*) cmake --preset "$1" -DEDGELLM_MLX=OFF ;;
    *) return 2 ;;
  esac
}
check_m203() {
  cmake --build --preset "$1" &&
    ctest --preset "$1" --no-tests=error --output-on-failure -R "$2"
}
case "$(uname -s)" in
  Darwin) preset=macos-arm64-debug ;;
  Linux)  preset=linux-arm64-debug ;;
esac
focused='^T-M2-03[.]'
prior='^T-(M0-06[.]|M1-05[.]cursor|M1-06[.]sampler|M2-0[12][.])'
configure_m203 "$preset" && check_m203 "$preset" "$focused"
```

Retain the [original red lease assertions](../../../artifacts/M2/M2.03/raw/review-reproduction.log). Save the new failing output before each fix. Extend existing cases in [Portable.cmake](../../../cmake/tests/Portable.cmake) and [Mlx.cmake](../../../cmake/tests/Mlx.cmake) through their current drivers. Keep the seven portable names and the Apple-only eighth case.

## Task 1 — Keep the immutable batch alive until release is safe

**Files** [plan.hpp](../../../src/execution/plan.hpp) and [plan.cpp](../../../src/execution/plan.cpp) for the test observation, [device_worker.cpp](../../../src/execution/device_worker.cpp) lines 122–145, 465–480, 640–676 and 835–1120 for ownership, [engine.cpp](../../../src/runtime/engine.cpp) lines 1462–1573 for rollback, [engine_transaction.cpp](../../../tests/integration/engine_transaction.cpp) for the wrapped mock.

**Finding** `ExecutionPlan::view()` exposes pointers into vectors owned by `CheckedBatch`. In `execute_advance`, the unproven submit, failed poll and device-loss paths call `staged_.reset()`. The retained `live_plan_` is an opaque backend handle. It does not own those vectors. Even when an exception leaves `staged_` intact, `park_quarantined` currently transfers only backend objects. In the opposite direction, owner rejection after staging can leave the batch allocated until another stage or shutdown.

**Interfaces** Keep `DeviceWorker::execute_advance(AdvanceRequest&) -> WorkerReply` and the successful move to `FencedReply::plan`. Use the existing `post_abort(std::uint64_t step_id) -> bool` and `wait_worker(EngineImpl&) -> WorkerReply`. Add `std::optional<ExecutionPlan> metadata` to the private `ParkedWorkerState`.

- [ ] **Write the lifetime regression.** Add an internal, normally null `set_plan_release_hook_for_test(void (*)(const ExecutionPlan&) noexcept) noexcept`. Call it immediately before destruction of a nonempty plan. In `wrap_prepare` record the identity of the owned arrays while they are live. Match the hook by those identities and intent, skipping moved-from objects. Use a scoped observer with atomic counters, install before starting the worker and clear after join. Never dereference a saved pointer after release. Count the real vector owner independently of backend release telemetry.
- [ ] **Exercise the boundaries.** Extend `test_event_lost_after_write`, `check_destruction_without_proof` and the existing device-loss and post-accept exception cases. In `test_staged_budget_rejection`, make the first estimate exceed the application limit in `wrap_estimate`, then allow the next request. Register at the end of `run_engine_matrix`. Capture the rejected plan's identity at estimate because prepare is never called. Use these assertions at separate barriers.

```cpp
// Lost event, after plain drain and failed teardown
CHECK(plan_releases.load() == 0);
CHECK(EngineAccess::residency(eng).outstanding_leases == 1);
// Successful proof and child-first cleanup
CHECK(plan_releases.load() == 1 && final_telemetry_clean(eng));
// Separate forced-destruction case, after rig.engine.reset()
CHECK(plan_releases.load() == 0 && rig.barrier->release_ok.load() == successes_before);
// Separate staged rejection, before the successor
CHECK(plan_releases.load() == 1 && rig.barrier->reserve_calls.load() == 0);
CHECK(rig.barrier->submit_calls.load() == 0);
```

- [ ] **See the failure.** Run `check_m203 "$preset" '^T-M2-03[.]quarantine$'` and `check_m203 "$preset" '^T-M2-03[.]engine$'` separately. Expect premature release on the lost event and missing release at idle after budget refusal. A normal two-token CPU/mock run must remain green.
- [ ] **Retain unproven work.** In `execute_advance` leave `staged_->plan` in place on `Unproven`, poll failure and all device-loss channels, including terminal operation status and both readbacks. Keep the exception path pinned too. Never use the `WorkerReply::Kind::fenced` label alone as proof. On successful readback, continue moving the plan and candidate into the reply. Verify the moved array addresses still match the ones presented at prepare. A genuine matching error fence may resolve without a result.
- [ ] **Resolve each exit.** Release the staged owner after successful child-first cleanup in the existing abort/decide path. Preserve it on refusal. On forced abandonment move the plan into `ParkedWorkerState::metadata` before the worker is destroyed. Transfer the owning vectors, never the stack descriptor. Do not add `staged_` to `has_pinned()` because a valid advance starts with a staged plan.
- [ ] **Unwind the other side.** After a successful stage, route local reservation rejection, failed claim, failed `Prepared` transition and failed advance posting through a single `abort_staged(EngineImpl&, std::uint64_t step_id) -> bool` helper in `engine.cpp`. Require the matching retired acknowledgment or retain the pending cleanup ID for retry. Preserve existing no-work lease resolution and exactly-once budget rollback. Do not send this abort after a possible transfer.
- [ ] **Verify and commit.** Run `check_m203 "$preset" '^T-M2-03[.](plan|protocol|submission|engine|quarantine)$'`. Expect 5/5, including a successful request after staged refusal. Commit `fix: [M2.03] retain batch storage through proven teardown (#20)`.

## Task 2 — Preserve every part of an unresolved reservation

**Files** [engine.cpp](../../../src/runtime/engine.cpp) lines 535–600, 1215–1266, 1606–1741, 2136–2273 and 2478–2512, [engine_internal.hpp](../../../src/runtime/engine_internal.hpp), [device_worker.hpp](../../../src/execution/device_worker.hpp) and [device_worker.cpp](../../../src/execution/device_worker.cpp) for forced containment, [engine_transaction.cpp](../../../tests/integration/engine_transaction.cpp) for fault injection and [execution_plan.cpp](../../../tests/unit/execution_plan.cpp) for reservation moves. Reuse [StepReservation](../../../src/execution/reservation.cpp) and [LocalBudget](../../../src/state/local_budget.hpp).

**Finding** Four quarantine exits in `run_device_step` call `reservation.commit()`. That preserves resident bytes but releases temporary peak, margin and writer ownership. Closed admission currently prevents another claim. The two failed identity checks also send a returned candidate to `route_close` before proving teardown. The ordinary mock's suppressed or malformed payload under a valid fence is a different case.

**Interfaces** Add `EngineAccess::budget_reserved_peak_bytes(Engine&) noexcept -> std::uint64_t` over the atomic budget accessor. Introduce a single move-only `QuarantinedStep` containing slot, active `StepReservation`, optional returned `ExecutionPlan` and optional returned `SequenceHandle`. Create it only by moving the live grant and any returned owners. Store one `std::optional<QuarantinedStep>` on `EngineImpl` after the budget and writer so those dependencies outlive the grant. Keep ordinary deferred-close charges separate. Define the hold in the private worker header alongside `FencedReply`. Move a single move-only containment package through `abandon`, `stop_worker`, `Command` and `park_quarantined` with the extra handles, budget and writer declared before the optional hold. Do not expose these internals in installed headers.

- [ ] **Write the failing accounting case.** In `test_quarantine_preserves_peak` use the wrapped mock's two-token first step. Give both estimate calls a test-only margin of 4, with the same estimate supplied to reserve. The mock's FP32 candidate costs 512 bytes and scratch costs `(260 + 2 * 32) * 4 = 1296`. Pause after acceptance, drop the event, withhold proof, fail teardown, then retry. Check the first three assertions while paused and after each unproven outcome. Run this in `run_quarantine_matrix`.

```cpp
CHECK(EngineAccess::budget_resident_bytes(eng) == kDefaultHostAllowance + 512);
CHECK(EngineAccess::budget_reserved_peak_bytes(eng) == 1300);
CHECK(EngineAccess::residency(eng).outstanding_leases == 1);
// Only after successful teardown and reclaim
CHECK(EngineAccess::budget_resident_bytes(eng) == kDefaultHostAllowance);
CHECK(EngineAccess::budget_reserved_peak_bytes(eng) == 0);
CHECK(EngineAccess::residency(eng).outstanding_leases == 0);
```

- [ ] **Test loss after output.** In `test_quarantine_after_first_token`, arm `poll_device_lost` only on the second accepted command using the existing barrier and submit counter. Require exactly one visible token, one failure terminal, zero restarts and no successor dispatch. At that point require `kDefaultHostAllowance + 512 + 768` resident and `(260 + 32) * 4` temporary bytes with the usual zero margin. Verify plain drain and timed-out shutdown change neither.
- [ ] **Test a mismatched reply.** In `test_returned_candidate_without_event`, clear only the reply event after successful readback and before the owner binds it. Add a normally null, scoped `set_reply_hook_for_test(void (*)(FencedReply&) noexcept) noexcept` at this handoff. Keep the worker’s real event intact. Count candidate close attempts and plan releases. Both counts must stay zero until proof.
- [ ] **Check control and move invariants.** Extend `run_inflight_control_through_poll_timeout` to compare the reserved peak at both existing barriers for all five controls. Require unchanged resident and peak bytes before the fence, then zero held peak. Extend `test_rollback_once` in `T-M2-03.plan` to check that moving the active grant keeps `writer.occupied()` true until the final owner rolls it back once.
- [ ] **See the failure.** Run `check_m203 "$preset" '^T-M2-03[.]quarantine$'`. Expect the current held peak to drop to zero at quarantine. Keep the red log separate from the pre-existing resident assertions.
- [ ] **Centralize the handoff.** In `run_device_step` use one owner-local helper for unclassified worker errors, unproven/device-lost replies and both failed lease observations. Require the accepted observation to return `execution::Phase::Submitted` and the fence to return `execution::Phase::Completed`. `CommandLease::on_accepted` can return a successful `Result` carrying `Quarantined` for a zero event. Preserve the original typed error. Move the live grant and any returned candidate and plan into the hold before calling `enter_quarantine`. Keep the committed source in its request. Never close an untrusted candidate here. Do not also credit its resident bytes to `quarantine_charge`. Include the held estimate once in `EngineAccess::residency` under `charge_mutex`. Keep `pending` as the queued-request count in mock JSONL.
- [ ] **Reclaim exactly once.** In `drain_shutdown_device` require successful explicit teardown with destruction proof, then child-first worker cleanup. Route any returned candidate and remaining source through the existing close/retry queue. Once acknowledged, retire the draining request and release the held grant once via its existing rollback accounting. Move the hold out under the leaf lock before destroying it. Finish with zero transient handles. Preserve existing post-fence success, error, replay and slow-reader behavior.
- [ ] **Cover forced destruction.** Pass any unresolved hold to `DeviceWorker::abandon` with its owning `unique_ptr<LocalBudget>` and `unique_ptr<WriterSlot>` through the stop command into the process-lifetime storage from Task 1. Move all three together so the grant cannot outlive its dependencies. Keep a single owner for each handle and batch. No release callback, rollback or backend call may run on abandonment. MLX still cannot prove destruction via ordinary drain.
- [ ] **Verify and commit.** Run `check_m203 "$preset" '^T-M2-03[.](plan|protocol|commit|engine|quarantine)$'`. Expect 5/5. Commit `fix: [M2.03] hold unresolved grants until physical reclaim (#20)`.

## Task 3 — Validate one terminal per request across all epochs

**Files** [trace_format.hpp](../../../tests/fault/trace_format.hpp) lines 114–155, 354–380 and 572–602, [completion_protocol.cpp](../../../tests/fault/completion_protocol.cpp) lines 759–826 and 936–1050.

**Reproduction** The current `validate` command accepted an empty file and three separate mutations of [mock.jsonl](../../../artifacts/M2/M2.03/raw/mock.jsonl). Append a copy of serial 3 as serial 129, same instance, slot and generation, epoch 4, KV 9→10. Keep the terminal or change it to `token` with `terminal_count=0`. Both variants passed. Duplicating token row 40 before its terminal and renumbering subsequent rows also passed. These edits preserve the existing overflow observations at serials 38 and 39.

**Interfaces** Keep `edgellm::test::trace::validate(std::span<const Record>) -> Verdict` and `accepts(std::span<const Record>) -> bool`. Key request outcomes by `(instance, slot, generation)` and produced steps by that key plus `epoch`.

- [ ] **Write `test_trace_request_outcomes()`** in the `trace` driver. Reuse `sequenced` and `phase_record`. Start with a committed token at epoch 2 and a terminal at epoch 3 on the same request. Append an epoch 4 terminal or token. Build separate controls for generation + 1, another instance, and two copies of the epoch 2 token before termination.

```cpp
CHECK(!accepts(std::span<const TraceRecord>{}));
CHECK(!accepts(second_terminal) && !accepts(token_after_terminal));
CHECK(!accepts(duplicate_token));
CHECK(accepts(reused_slot) && accepts(other_instance));
CHECK(accepts(token_then_terminal_same_step));
```

- [ ] **See the failure.** Run `check_m203 "$preset" '^T-M2-03[.]trace$'`. Require the new assertions to fail against the old validator. Check diagnostics for `duplicate terminal`, `token after terminal`, `duplicate token` and `empty trace` after the fix.
- [ ] **Implement the checks.** Reject empty input and bound reads to `kMaxRecords` (65,536). In `test_trace_writer_bounds`, check that a stream at the bound parses and one extra record fails before insertion. Count every terminal once per request even across epochs. Reject a later token and a second token for the same dense step. Retain the current cursor continuity, generation and overflow checks. Allow physical cleanup and a suppression decision after a client terminal. A partial observation need not contain a terminal.
- [ ] **Verify and commit.** Rerun the trace case. Then run the command below against both original mock files. Expect 128 accepted rows each, all corrupted copies rejected with a nonzero exit, and no reliance on shifting a serial to trigger an unrelated error. Commit `test: [M2.03] reject duplicate outcomes across request epochs (#20)`.

```sh
evidence=artifacts/M2/M2.03
validator=build/$preset/edgellm_m2_completion_protocol
"$validator" validate "$evidence/raw/mock.jsonl" "$evidence/raw/linux-arm64-mock.jsonl"
```

## Task 4 — Match native decisions and retirement to the original submission

**Files** [trace_format.hpp](../../../tests/fault/trace_format.hpp) lines 137–172 and 249–441, [completion_protocol.cpp](../../../tests/fault/completion_protocol.cpp) lines 672–826, [mlx_fence.cpp](../../../tests/integration/mlx_fence.cpp) lines 1030–1160.

**Reproduction** Each of these independent edits to a copy of [mlx-fence.jsonl](../../../artifacts/M2/M2.03/raw/mlx-fence.jsonl) passed the current executable. Serial 6 cited submission 1 instead of 8. Serial 7 cited submission/fence 1/2 or fence 0. Serials 5–7 claimed zero expected and available K/V. An extra retirement named generation 7. Serial 27 claimed `owner_committed` after the early aborted client terminal at serial 25.

**Interfaces** Reuse Task 3's `Verdict`. Keep `Record` compatible with the archived JSONL. Use the native driver's existing `FenceObservation::expected_outputs` and `available_outputs` to prove logits availability and write both counts into each measured parity step. JSONL alone currently records K/V counts.

- [ ] **Write `test_native_command_identity()`.** Make independent copies of `native_command_trace()`, whose submit, fence, decision and retirement sequences are 10, 11, 12 and 13. Correct `native_early_client_terminal_trace()` to end with `owner_suppressed` and phase `aborted`. Its current positive fixture follows an aborted terminal with a commit. Retain that version as a negative control.

```cpp
auto wrong_submit = native_command_trace();
wrong_submit[1].submit_sequence = 9;
auto wrong_fence = native_command_trace();
wrong_fence[2].fence_sequence = 10;
wrong_fence[2].submit_sequence = 9;
CHECK(!accepts(wrong_submit) && !accepts(wrong_fence));
CHECK(!accepts(zero_roots) && !accepts(orphan_retirement));
CHECK(!accepts(commit_after_cancel) && accepts(native_early_client_terminal_trace()));
```

- [ ] **See the failure.** Run `check_m203 "$preset" '^T-M2-03[.]trace$'`. The mismatched rows are individually ordered. Require rejection for identity, root count or cancellation, as applicable.
- [ ] **Join the evidence.** For each produced native command require exactly one proven fence, one owner decision and one retirement. Match request and epoch, nonzero submit/fence identities, KV range and positive equal expected K/V layer counts across the three rows. Require every root available and `submit < fence < decision < retirement`. Reject orphan retirement for an engine step. Keep epoch-zero direct fences and withheld-root/sync controls separate. An aborted, unproduced client terminal before the fence permits only suppression of that live step. A successful client terminal may be observed independently of retirement.
- [ ] **Prove the output path.** In `test_cancellation_after_enqueue` require exactly one captured physical command before inspecting it, one suppressed decision, zero early releases and no token. Use the existing enqueue barrier to hold the worker until the cancel terminal is read. Check the actual output counts for every successful native step, including zero for intermediate prefill. Preserve the missing-last-V and skipped-synchronization failures.
- [ ] **Verify and commit.** Run `check_m203 "$preset" '^T-M2-03[.]trace$'`, then `"$validator" validate "$evidence/raw/mlx-fence.jsonl"`. Expect all 28 original records and seven engine decisions to validate. On Metal run `check_m203 macos-arm64-debug '^T-M2-03[.](trace|mlx_fence)$'`, expecting 2/2. Commit `test: [M2.03] verify native fence identity through retirement (#20)`.

## Task 5 — Requalify the implementation and reconcile issue #20

**Files** [M2.03 evidence directory](../../../artifacts/M2/M2.03/) including `raw/`, `transition-faults.csv`, `parity.json`, `environment.json`, `gate-inputs.json`, `gate.json` and `README.md`. Update only the [M2.03 work package](../../implementation/detailed/M2-engine-memory.md#m203--completion-adapter-and-transactional-state) for this result. Follow the [execution guide](../../implementation/high-level/00-execution-guide.md).

**Inputs and result** Use one committed source revision for fresh Mac and Linux runs. Save unedited command output, exit codes, exact test inventories, UTC timestamps, target, compiler, SDK, CMake options, lock digests, seed 2 and raw-file hashes. Keep historical logs and pins identifiable. Record each new observation under its actual target.

- [ ] **Run the matrix.** Use the functions from the test loop on the corresponding native host. Save each preset's inventory and verbose results to separate files. Stop on the first nonzero exit and investigate. Keep ASan+UBSan and TSan separate. Check the TSan logs explicitly for warnings.

```sh
qualify_m203() {
  configure_m203 "$1" &&
    cmake --build --preset "$1" &&
    ctest --preset "$1" -N -R "$focused" &&
    ctest --preset "$1" --no-tests=error --output-on-failure -V -R "$focused" &&
    ctest --preset "$1" --no-tests=error --output-on-failure -V -R "$prior"
}
case "$(uname -s)" in
  Darwin)
    qualify_m203 macos-arm64-debug &&
      qualify_m203 macos-arm64-release &&
      ctest --preset macos-arm64-debug --no-tests=error --output-on-failure ;;
  Linux)
    for variant in debug release asan tsan; do
      qualify_m203 "linux-arm64-$variant" || exit 1
    done ;;
esac
```

- [ ] **Check exact names.** Require `T-M2-03.{plan,submission,protocol,commit,engine,quarantine,trace}` on all four Linux ARM64 presets, plus `mlx_fence` on both Mac presets. Expect 17 Linux and 18 Mac predecessor cases on this baseline. Verify the [CI inventory guard](../../../.github/workflows/linux-arm64-ci.yml) on the corrected code, both core audits on Mac (`^T-(M0-01|M2-02)[.]core_audit$`), and the full Mac debug suite (72 at baseline). Reject skips, missing names, sanitizer findings and empty selections.
- [ ] **Generate new evidence in the build directory first.** Run the following from the worktree root on each host with `preset` set to its debug preset. Capture the driver and validation output alongside the files. Retain the Mac mock and MLX files and the Linux mock as `raw/linux-arm64-mock.jsonl`. Preserve separate original and corrected results.

```sh
bin=build/$preset
out=$bin/m203-evidence
mkdir -p "$out"
"$bin/edgellm_m2_engine_transaction" --trace "$out/mock.jsonl" &&
  "$bin/edgellm_m2_completion_protocol" validate "$out/mock.jsonl" || exit 1
if [ "$preset" = macos-arm64-debug ]; then
  "$bin/edgellm-m2-mlx-fence" --trace "$out/mlx-fence.jsonl" --parity "$out/parity.json" &&
    "$bin/edgellm_m2_completion_protocol" validate "$out/mlx-fence.jsonl"
fi
```

- [ ] **Score the three acceptance rows.** Link each to the initial failing assertion, corrected test, transition or parity record and raw log. Count actual observations again after extending the matrix.

| #20 acceptance | Required evidence before marking complete |
|---|---|
| 1 · Transaction and controls | Proven pre-submit rejection restores the prior state, grant and metadata. Cancel, repeated cancel, deadline, detach and shutdown retain the lease across timeout. Reject stale generation, epoch, prior cursor, processed count and duplicate rows. No token, cursor, history or RNG change leaks from a rejected step. |
| 2 · Quarantine and terminal uniqueness | Add fault CSV rows for lost metadata, held peak, second-step loss, unmatched returned event and failed/withheld teardown. Record before, pending, quarantined and reclaimed bytes, lease count, actual release proof and terminal count. Require zero premature reuse, duplicate terminals and fatal restarts. A successful retry ends with zero live transient handles. Forced containment retains ownership. |
| 3 · Native fence and parity | On the locked FP32 tiny-GQA fixture compare full 8-token prefill, split 3/3/2 and decode against CPU reference and oracle. Require both layers' K and V and each selected logits row materialized on the same stream. Use `abs(actual-reference) <= 0.05 + 0.05*abs(reference)` elementwise and greedy IDs `173, 93` exactly. Require six committed steps and one cancelled suppression, each fenced and retired. Retain both negative controls. |

- [ ] **Verify provenance.** Commit new raw evidence separately from the code. Pin that evidence commit in a later metadata commit. Recompute SHA-256 over inputs from the code revision, raw files from the evidence revision and final metadata from the reviewed tree. Omit the manifest's own digest. Verify every gate link exists. Use `ctest` for the focused MLX command when refreshing the manifest. Do not copy its historical `cmake --preset … -R` typo.
- [ ] **Make the decision.** Use `PASS`, `FAIL`, `NOT_RUN` or justified optional `N/A`. Missing required Metal or native Linux evidence is `NOT_RUN` and holds closure. Keep the separate GPU capture and allocator measurements in their original optional rows. The JSONL fence trace and parity measurements are required. Request backend-owner review of the corrected revision. Reconcile the eight unchecked M2.03 work-package items with linked proof, preserving the dated results. Commit `test: [M2.03] record quarantine and native fence evidence (#20)`. Recommend closing #20 only once the three rows pass and their reviewed changes have merged.
