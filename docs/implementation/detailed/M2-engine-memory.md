# M2 · Portable engine and memory governance implementation plan

> **For agentic workers** Use `superpowers:subagent-driven-development` or `superpowers:executing-plans` for task-by-task implementation. Track each step with its checkbox.

**Goal** Turn the M1 native decoder into a bounded, embeddable service that survives cancellation, delayed completion and resource pressure.

**Architecture** One portable owner changes logical state and the ledger. One device owner executes a single outstanding command. Input, output and control channels stay bounded while the backend holds physical leases through the actual fence.

**Tech stack** C++20, C11-compatible ABI, CMake/CTest, native ARM64 Linux CPU-reference/mock, native ARM64 macOS MLX, separate sanitizer builds.

**Spec** Weeks 5–6. Start from M0.06 contract decisions and M1 correctness, including the M1.05 dense cache, M1.06 sampling and M1.07 model evidence. FR-02/04/05 and NFR-01/02/05 apply. [Plan index](README.md) · [Milestone outline](../high-level/M2-engine-memory.md) · [Architecture §14](../../design/draft/02-detailed-architecture.md#14-rfc-02-implementation-contracts-normative-design) · [Execution guide](../high-level/00-execution-guide.md)

## Global constraints

- Use the M1 C++20 `Result<T>` and typed statuses. Keep backend headers private and the runtime independent of Python and networking.
- External `RequestId` is unique. Internal `RequestKey{slot,generation}` identifies a slot lifetime. An epoch identifies one execution. Check all three at their respective API boundaries.
- Preserve `Cursor{prompt_len,history_len,committed_kv,emitted}`, retained tokens and `EmitPolicy::{none,next_token,greedy_verify}`. Verification mode is reserved for M6. Transfer ownership of immutable `BatchIR` storage through completion.
- A deadline or lost connection changes logical state immediately. Only a proven fence or verified context destruction permits physical reclaim. No transparent restart of partially streamed requests after fatal device loss.
- Commands below are future acceptance steps. On each native host configure and build its preset before CTest, e.g. `cmake --preset linux-arm64-debug` and `cmake --build --preset linux-arm64-debug`. Rebuild after every edit. Register the named tests before running the red check. A missing test or a skipped required backend leaves evidence incomplete.

## Review focus

| Risk | Regression that must expose it |
|---|---|
| Saturated ingress and a stalled consumer both conceal a deadline | T-M2-01 fills both channels, advances the clock and observes one terminal result |
| Slot or typed-handle reuse binds an old operation to a new owner | T-M2-01 exhausts generations and T-M2-02 crosses handle kinds/owners |
| Driver fails between accepting work and returning an event | T-M2-03 holds all leases and blocks admission until verified destruction |
| Reallocated dense KV and allocator-retained memory disappear from the ledger too early | T-M2-04 reaches the exact cap while both roots are live and checks physical reclaim |
| Shutdown timeout destroys state used by a worker | T-M2-06 retries drain after a delayed fence and checks every live handle |

## File map

| Area | Responsibility |
|---|---|
| `include/edgellm/engine.hpp`, `src/runtime/` | Public service API, table, bounded ingress and event loop |
| `include/edgellm/backend/`, `src/execution/`, `backends/*/registration.cpp` | ABI negotiation, built-in registry, immutable submission and retirement |
| `src/state/`, `backends/mlx/runtime/` | Logical memory budget, physical estimates, roots and fences |
| `backends/mock/`, `tools/trace_replay/`, `tests/` | Virtual time, faults, replay and platform qualification |

### M2.01 — Request table, event loop and ingress

**Owner/dependencies** — A (runtime), after M0.06 and M1 lifecycle/sampling semantics. Evidence in `artifacts/M2/M2.01/`.

**Files** — `include/edgellm/engine.hpp`, `src/runtime/{engine,request_table,event_loop,queue}.cpp`, `tests/unit/request_lifecycle.cpp`, `tests/integration/engine_queues.cpp`, `tests/CMakeLists.txt`.

**Interfaces** — Use the public API from RFC §3. `Engine::submit(RequestSpec) -> Result<RequestHandle>` accepts owned input IDs, generation/sampling limits, isolation domain and monotonic deadline for the loaded model. `poll(RequestHandle&, std::chrono::milliseconds) -> Result<Event>` yields a token or terminal event. `void cancel(RequestId) noexcept` signals the request identified by `RequestHandle::id()`. `shutdown(std::chrono::milliseconds) -> Result<void>` reports the drain outcome. The move-only handle owns client lifetime and a bounded mailbox. A poll timeout is distinguishable from a request deadline.

- [x] Register T-M2-01. With one token slot and full ingress, queue a token, cancel twice and advance virtual time. Drain the pending token then assert `terminal_count(id) == 1 && outstanding_cancel_nodes() <= slot_count`. Race submit/cancel and include a consumer blocked in poll during shutdown.
- [x] Red — run `ctest --preset linux-arm64-debug --no-tests=error --output-on-failure -R '^T-M2-01'`. Expect a failing lifecycle assertion from a minimal API seam before terminal capacity is reserved.
- [x] Implement count/byte-limited admission under the ingress mutex. Check size arithmetic and reserve the request mailbox/ID atomically with enqueue. Return backpressure without exposing an accepted ID on failure. Wake one owner `std::jthread`. Release ingress lock before backend calls.
- [x] Implement Queued → Runnable → InFlight, InFlight → Draining on cancellation, and Runnable → Preempted → Queued for replay. Use Finished, Cancelled or Failed for terminal outcomes. Table-test every state/event pair, including duplicate terminal, deadline in each live state, max-new=0 and disconnected client. Start with an injectable manual clock. Reject unsupported transitions explicitly.
- [x] Bind an out-of-band cancellation flag and a terminal slot to each accepted request. On output overflow terminate the slow request visibly without waiting for a reader. Wake pollers on terminal/shutdown. Dropping the handle detaches the reader and signals cancel. Reclaim its client mailbox when references drain while keeping submitted device leases alive. Repeated cancellation and cancellation after termination are harmless.
- [x] Advance generation only when all old leases/mailbox references are resolved. At wrap retire that slot. Reject external-ID exhaustion before wrap. Inject a near-wrap allocator and a stale ID to prove the replacement request is untouched.
- [x] Green — rerun `ctest --preset linux-arm64-debug --no-tests=error --output-on-failure -R '^T-M2-01'`. Expect each accepted request to reach one terminal event after drain, bounded queue bytes/count and identical virtual-time replay.
- [x] Commit the public contract and lifecycle tests together. Attach transition matrix, queue watermarks and seeded race trace.

**Result (2026-12-13)** — `PASS` at `b0747b9`. The
[package evidence](../../../artifacts/M2/M2.01/README.md) covers owner wakeups,
cross-engine IDs, seeded replay, control races and single-command dispatch.
The owner checks completion epochs before publishing, drains shutdown without
redispatch and checks the deadline again before issuing the next command.
[Linux ARM64 CI](https://github.com/skg7on/EdgeLLM/actions/runs/49053367141)
ran both tests on debug, release, ASan/UBSan and TSan.

### M2.02 — Backend contract and registry

**Owner/dependencies** — A/B (runtime/backend), after M0.06 and M1 model registration. Evidence in `artifacts/M2/M2.02/`.

**Files** — `include/edgellm/backend/{abi.h,cpp_adapter.hpp}`, `src/execution/{registry,capabilities}.cpp`, `backends/{mock,mlx,cpu_ref}/registration.cpp`, `cmake/Platform.cmake`, `tests/conformance/{registry.cpp,abi_c11.c}`, `tests/CMakeLists.txt`.

**Interfaces** — Use §14.4's typed `ellm_model_caps`, `ellm_batch_desc`, `ellm_memory_estimate`, `ellm_completion` and table signatures for `ellm_estimate/prepare/submit/poll`. Registry input is an explicit backend ID and requested profile. Output is a device/model-scoped negotiated profile and typed handles or a capability error. M6 exercises the preview table and freezes it after M8 device feedback.

- [x] Register T-M2-02. Fixture registers mock twice, opens two devices and passes a state from device A as a plan to device B. Assert duplicate ID, wrong kind and wrong owner each fail with typed error before dispatch. Feed undersized/version-mismatched headers, overflowing ranges and missing required functions.
- [ ] Red — `ctest --preset linux-arm64-debug --no-tests=error --output-on-failure -R '^T-M2-02'` must expose acceptance of an invalid descriptor/handle in the initial adapter seam.
- [x] Validate fixed-width lengths, headers and selected result tag. Distinguish call status from pending/completed operation status. Each per-item result carries key, epoch, processed count, selected logits/token and preserved/replaced/invalid state. Implement allocating-side release and exception barriers.
- [x] Register the platform's built-ins from an explicit list. Probe device, load model, then intersect limits for model, shape, dtype, context and layout. For unknown ID fail lookup. For unsupported requests return typed error or the explicitly permitted fallback with its actual profile.
- [x] Wrap device/model/state/reservation/plan/event/result handles in move-only owners and enforce release order. Compile the header as C11. Run tiny CPU/mock requests through the same table. Audit exported core headers/dependencies for accelerator leakage.
- [x] Green — `ctest --preset linux-arm64-debug --no-tests=error --output-on-failure -R '^T-M2-02'` and `ctest --preset macos-arm64-debug --no-tests=error --output-on-failure -R '^T-M2-02'`. Expect CPU/mock on both and native MLX registration on Mac, with explicit rejection of unsupported profiles.
- [x] Commit the registry and adapters. Archive negotiation matrix, include/link audits and C11 compile output.

**Result (2026-12-13)** — `PASS` at `f47ec4e` (CI-tested tree; production code
`978ffee`, after the PR #89 review fixes `b0f48ed`, `209de22` and `978ffee`);
see the [package evidence](../../../artifacts/M2/M2.02/README.md) and
[gate](../../../artifacts/M2/M2.02/gate.json). The round-2 review fixes bound
MLX telemetry output, tie transfer state to handle lifetime with release
observers, reclaim no-result errors, bound profile-row vocabulary for logits
and tokens, and remove the 64-read horizon. `ellm_profile_row` grew from 64 to
72 bytes at draft ABI 1.1 for `vocab_size`. On macOS all nine `T-M2-02` cases
pass in debug and release (eight portable plus the Apple-only MLX
registration), the full debug suite is 64/64, and the
[negotiation matrix](../../../artifacts/M2/M2.02/README.md#negotiation-matrix)
matches. The extended core audit rejects synthetic MLX include/link,
missing-execution-TU, libmlx/Python dependency and accelerator-symbol inputs
before its clean pass. Final-head [Linux ARM64 CI run
49086639771](https://github.com/skg7on/EdgeLLM/actions/runs/49086639771) ran the
portable filter on debug, release, ASan/UBSan and TSan: 8/8 on each preset,
with the inventory asserted at exactly eight portable cases and no MLX case on
Linux. MLX registration, probe and model caps are verified; execution is
rejected before allocation and remains M2.03.

### M2.03 — Completion adapter and transactional state

**Owner/dependencies** — B/A, after M2.01–02. Evidence in `artifacts/M2/M2.03/`.

**Files** — `src/execution/{plan,reservation,completion}.cpp`, `src/state/sequence_state.cpp`, `backends/mlx/runtime/{executor,events}.cpp`, `tests/fault/completion_protocol.cpp`, `tests/integration/mlx_fence.cpp`, `tests/CMakeLists.txt`.

**Interfaces** — Immutable plan owns packed arrays and `StepIntent{key,epoch,prior_kv,query_count,emit}` until release. Normalize typed submit to rejected-with-no-work, accepted-with-event, or unproven/quarantined. `apply_completion(Plan&, ExecutionResult) -> Result<void>` runs on the logical owner.

- [x] Register T-M2-03. Accept a write, cancel, force a timeout, then return a real fence. Assert `leases_before_fence == 1 && emitted_delta == 0`, followed by `leases_after_fence == 0`. Inject ambiguous submit failure with no usable event and assert admission stops with the roots still charged.
- [x] Red — `ctest --preset linux-arm64-debug --no-tests=error --output-on-failure -R '^T-M2-03'` must detect premature release by a seam that treats submission as completion.
- [x] Adapt the M1 single-request byte budget to a move-only reservation for this first transaction test. Take private ranges and leases before exposing a prepared descriptor. Roll back on prepare error, pre-submit cancel or proven submission rejection. Preserve old and candidate dense roots while submitted. Let ingress/cancel handlers progress during execution. M2.04 supplies the multi-request ledger behind the same reservation.
- [x] Implement the M0-validated completion primitive on the device owner. As the conservative fallback, evaluate all selected output and KV roots and synchronize before signaling. Trace submit and observed fence separately.
- [x] For a completed plan validate every item's key, epoch, prior cursor and processed count before publication. Advance, sample and publish output once. For cancellation suppress emission. On error retain proven intact state or invalidate touched state and reset valid KV. Permit replay only for a recoverable request with retained history and legal continuation.
- [x] Inject each transaction transition failure, including partial writes, duplicate result, stale generation, wrong epoch and shutdown. Use live lease identity to resolve the original command. Ignore a duplicate only if already resolved. Unmatched live identity is an invariant failure. Quarantine ambiguous/fatal work until verified teardown.
- [x] Green — `ctest --preset linux-arm64-debug --no-tests=error --output-on-failure -R '^T-M2-03'` and `ctest --preset macos-arm64-debug --no-tests=error --output-on-failure -R '^T-M2-03'`. Expect zero premature reuse/double terminals and materialized cache/output parity on real MLX.
- [x] Commit transaction and completion changes with backend-owner review. Save transition fault matrix and a Mac fence trace.

**Result (2026-12-14)** — `PASS` at the tested revision `6e47361`, evidence
revision `f4483933276b2d459ed729d89c1e010656e67638`; see the
[package evidence](../../../artifacts/M2/M2.03/README.md) and
[gate](../../../artifacts/M2/M2.03/gate.json). Production code is `19e739a`
(Tasks 1–6) plus the earlier review fixes `bf592e0`, `2653455`, `c73df80`,
`e597157`, `cb42bf9`, `40fadc6` and the complete PR #96 backend-owner review
wave in `6e47361`: gate-serialized live cancellation/deadline/shutdown controls
rechecked at submit and publication, approved-estimate binding with drift
rejection before reserve, device loss through either status channel,
child-first physical cleanup with retained refused owners/charges and timeout
until acknowledgement, discarded overflow KV charges retained through close
acknowledgement, unbounded polling of a known pending event with bounded
interval, worker-thread session open/release, legacy transaction negotiation
rejection, telemetry-verified teardown with unreachable-child reclamation, and
MLX fence/owner-decision/retirement traced separately. Every P1 and additional
review item has a regression test and no item is deferred. On macOS ARM64 all
eight `T-M2-03` cases pass in debug and release (seven portable plus the
Apple-only `mlx_fence`), and the full debug suite is 72/72. On native Linux
ARM64 `debug`, `release`, `asan` (ASan+UBSan) and `tsan` the seven portable
cases pass 7/7 each and the predecessor filter passes 17/17 each with zero
ThreadSanitizer warnings, reproduced in the Multipass aarch64 Ubuntu 26.04 VM
(GCC 15.2.0) and in fixed-head GitHub Actions [Linux ARM64 CI run
49282785591](https://github.com/skg7on/EdgeLLM/actions/runs/49282785591). The
macOS mock trace has 112 observations, the native MLX trace 25, and the
Linux-prefixed mock trace 112; all pass the independent validator, including
new negative controls for a published MLX row without a fence and
verified-teardown rows with live handles. The core audit passes on macOS and
Linux.

**Re-review result (2026-12-20)** — `PASS` at corrected revision
`f5fa104fd8a3bf5ef9c6920551478a2582e7f174`, evidence revision
`65985e93455a9ea0675242f6fac35b6b6cf03ac0`; see the [package evidence](../../../artifacts/M2/M2.03/README.md)
and [gate](../../../artifacts/M2/M2.03/gate.json). The PR #96 re-review fix wave
preserves `device_lost` through result and selection readback, retains refused
sequence ownership and resident charges through close/cleanup, blocks claims
while retirement is unresolved, keeps quarantined owners and the backend
session alive through forced shutdown without proof, traces one actual owner
decision per MLX step with early `client_terminal` rows distinct and validates
fence → decision → retirement by command identity, and exercises real poll
`TIMEOUT`s with accumulated detach transitions. macOS debug/release pass 8/8
and the full debug suite passes 72/72; the four Linux ARM64 presets were
rebuilt and rerun in the Multipass VM (7/7 M2.03 and 17/17 predecessor each,
zero TSan warnings). The macOS/Linux mock traces have 128 observations and the
native MLX trace 28 with seven owner-decision rows; all validate, including
missing-owner-decision and verified-teardown controls. The fixed-head GitHub
Actions [Linux ARM64 CI run
50036512946](https://github.com/skg7on/EdgeLLM/actions/runs/50036512946) passed
at head `241228d` (source tree identical to `f5fa104`) on all four presets with
the seven-case M2.03 inventory, and CodeQL run 50036512708 passed. Backend-owner
review of `f5fa104` was recorded 2026-12-20 by `@skg7on`.

**Closure result (2026-12-26)** — `PASS` at tested revision
`01f9f4eb20453c619957d5c9759a60468132ab02`, evidence revision
`1804e3ad8dc2426152cb53c4bc327dd2a044ffa7`; see the
[package evidence](../../../artifacts/M2/M2.03/README.md) and
[gate](../../../artifacts/M2/M2.03/gate.json). The closure keeps the owned
batch metadata and the full unresolved reservation grant (resident bytes, held
peak, margin and writer slot) alive through quarantine and forced containment
until verified teardown or child-first cleanup; returned candidates and plans
from failed identity checks are never closed early; owner-side pre-submit
rejections abort the staged batch through one helper; and trace validation now
enforces per-request terminal and dense-step token uniqueness, native
fence/decision/retirement identity with positive equal root counts, and linear
bounded parsing. Red controls and the raw logs are preserved in the raw snapshot commit
`1804e3ad8dc2426152cb53c4bc327dd2a044ffa7` (see `gate-inputs.json`); all green
evidence is refreshed at `01f9f4e`. macOS debug and release pass 8/8 `T-M2-03` cases and the full debug
suite passes 72/72; the four Linux ARM64 presets were rebuilt and rerun in the
Multipass VM and passed 7/7 M2.03 with 17/17 predecessor cases and no
sanitizer diagnostics, matching fixed-head GitHub Actions [Linux ARM64 CI run
51925729028](https://github.com/skg7on/EdgeLLM/actions/runs/51925729028) at
head `01f9f4e`. The macOS and Linux mock traces have 133 observations and the
native MLX trace 28 with seven owner decisions; all validate, and nine
mutated trace copies are rejected. Backend-owner review of `01f9f4e` is
requested and not yet recorded. The single-request reservation seam remains
for the M2.04 shared ledger and pressure policy, M2.05 100,000-operation
replay, and the M2.06 installed engine and CLI path.

Deviations and handoff: Metal capture is `N/A`
(`edgellm_m2_mlx_fence` emits the bounded JSONL fence trace, not
`MTLCaptureManager`); existing capture tests still cover that path. Numeric
parity maxima are recorded (K/V `0.02656`, selected logits `0.03721`) with
per-layer arrays and separate fence/decision/retirement observations. The MLX
adapter cannot prove context destruction from a no-op drain, so a quarantined
MLX engine stays contained and unreleasable under the Task 5 policy until the
process terminates. Allocator observations and process footprint are left to
M2.04 and M5. M2.04 supplies the shared multi-request ledger behind the
single-request reservation seam, M2.05 the 100,000-operation deterministic
replay, and M2.06 the installed engine and CLI path.

### M2.04 — Budget governor and reservation ledger

**Owner/dependencies** — A/B, after M2.02–03. Evidence in `artifacts/M2/M2.04/`.

**Files** — `src/state/{budget_governor,ledger,allocator}.cpp`, `backends/mlx/runtime/memory.cpp`, `tests/unit/budget_governor.cpp`, `tests/integration/footprint.cpp`, `configs/test_profiles/memory.json`, `tests/CMakeLists.txt`.

**Interfaces** — `try_reserve(MemoryEstimate) -> Result<Reservation>` takes `extra_resident_bytes`, `extra_peak_temp_bytes`, `required_free_slots` and `confidence_margin` from §14.3. A reservation binds bytes and slots atomically. Reconciliation consumes backend allocation identity, byte count and proof of physical release.

- [ ] Register T-M2-04 using a 100-byte cap. Charge 60 resident bytes including the old dense root, 10 pending peak, 20 replacement, 6 staging and 4 margin. Assert equality accepts, one extra byte rejects, an occupied arena slot changes no resident bytes, and missing slots reject at the same byte total.
- [ ] Red — `ctest --preset linux-arm64-debug --no-tests=error --output-on-failure -R '^T-M2-04'` must catch over-admission when the pending peak or old root is omitted.
- [ ] Implement checked sums of resident + pending + new resident + new temporary + margin. Key resident W/K/X/H/A allocations by physical identity. Count load staging, graph buffers, queue metadata/readback and allocator-retained capacity once. Keep the old root resident until physically reclaimed.
- [ ] Serialize reservation attempts through the owner. Test two individually admissible estimates whose sum exceeds the cap. Reject overflow. On estimate growth require an amended reservation before allocation, otherwise shrink/reject. A backend reporting an unapproved allocation stops new work and records the contract violation.
- [ ] Convert reserved bytes into actual resident charges atomically, then return only unused capacity. Retain retiring charges through fence and physical reclaim. Cover prepare/submit rollback and quarantined allocations at every reconciliation point.
- [ ] Sample MLX active/cache/peak, separately owned Metal resources, OS footprint, pressure and swap as distinct series. On pressure stop admission, trim optional scratch, evict inactive cache when available, then preempt only fenced low-priority sessions with history. Resume past a configured low watermark. Record the pressure action when no victim exists.
- [ ] Green — `ctest --preset linux-arm64-debug --no-tests=error --output-on-failure -R '^T-M2-04'` and `ctest --preset macos-arm64-debug --no-tests=error --output-on-failure -R '^T-M2-04'`. Expect bounded mock peaks, plateau after repeated cycles and a real-device footprint series with deviations from tracked bytes explained.
- [ ] Commit the ledger and pressure policy. Archive mock accounting timeline, configured limits, Mac counters and pressure decisions.
- [ ] Use these measurements to draft the M7 capacity matrix by model, KV format, context, active requests and physical RAM. Report persistent weights, KV, scratch peak, retired-but-charged bytes, and OS footprint separately.

**Result (2027-01-01)** — `PASS` at tested revision
`92b39844b55458d73fbb6c7980ac5196ba97f1f6`, evidence revision
`c02d3ea6cc668460488c496f8efbb86a8edd2af7`; see the
[package evidence](../../../artifacts/M2/M2.04/README.md), [gate](../../../artifacts/M2/M2.04/gate.json)
and summary `accounting.json`, `pressure.json`, `footprint.json` and
`capacity.json`. The ledger, allocation identity/reclaim, memory-report
extension, startup/transaction ledger ownership, hysteresis pressure governor
and bounded-cycle qualification are implemented, including the PR #111 max
review-fix wave (replay/preemption charge release on close, slot and table
sizing with matching host-baseline mailbox/ledger accounting, mandatory KV and
model-attributed load facts, worker report validation and malformed-record
suppression before emission, pending-decision stop resolution, same-batch slot
conflict rejection, teardown reclaim sweep, startup wake ordering, MLX staging
quote and first-fit negotiation) and the second review round (confirmed
startup closure with parking on refused release, staged-report abort before
advance, serial-ordered execution release validation, overlapping prepared
alias slot accounting, pre-sized staging reads with capacity slack, and device
owner preservation across closure retries). macOS debug and release pass 8/8
`T-M2-04` cases (seven portable plus `footprint`) and the 20-case predecessor
regression; fixed-head GitHub Actions [Linux ARM64 CI run
53114130909](https://github.com/skg7on/EdgeLLM/actions/runs/53114130909) at the
same head passes 7/7 portable `T-M2-04` cases in debug, release, ASan/UBSan
and TSan with no sanitizer findings. The raw snapshot commit
`c02d3ea6cc668460488c496f8efbb86a8edd2af7` preserves raw logs, JSONL
observations, inventories, environment and red controls (earlier review and
pre-review snapshots remain at `d20f2f2d900e32e388b2ed4814b8b2ca01a87ab7` and
`5552d8abf38c10e713c1373f5a5a5abeb0d6abe4`); the working tree keeps summary
evidence only with digests and reproduction commands in
`gate-inputs.json`. Deviations and handoff: optional overlap/speculation,
scratch trimming and cache eviction are unavailable in this profile and are
recorded as such by the governor; preemption requires explicit low-priority
designation; the Mac footprint series uses the tiny dense MLX fixture and does
not qualify installed Qwen models (`capacity.json` marks Qwen rows `NOT_RUN`),
leaving installed-model capacity evidence to M2.06/M7. PR #111 review findings
are fixed and merged as `d661b88`; issue #21 remains open for acceptance closeout.

### M2.05 — Mock backend, deterministic trace and property tests

**Owner/dependencies** — C (validation), after M2.01–04. Evidence in `artifacts/M2/M2.05/`.

**Files** — `backends/mock/{clock,executor,memory,faults}.cpp`, `tests/property/lifecycle.cpp`, `tools/trace_replay/{main.cpp,schema.json}`, `configs/test_profiles/lifecycle.json`, `tests/CMakeLists.txt`.

**Interfaces** — Replay input is a seed plus virtual-time actions. Output records sequence, time, opaque request identity/generation, epoch, cursor before/after, resource deltas, path, completion and terminal state. Persist private synthetic test inputs only in the reproduction fixture. Default traces omit prompt text, IDs of tokens and raw namespace keys.

- [x] Register T-M2-05. Exercise submit/reserve/preempt/complete/fail/reclaim/cancel/stop, delayed and reordered events (including stale injections). Assert `replay(seed).transitions == replay(seed).transitions` from independent runs and `live_handles_after_drain == 0`.
- [x] Red — `ctest --preset linux-arm64-debug --no-tests=error --output-on-failure -R '^T-M2-05'` must fail when the test's negative control injects an illegal reclaim and the initial invariant checker accepts it.
- [x] Implement virtual clock, finite memory, deterministic token/latency function of query/context/batch and programmable faults. Drive clock to the next arrival, deadline or device event with stable tie-breaking.
- [x] Generate at least 100,000 seeded lifecycle operations per qualification run. Check unique terminal, cursor monotonic emission, budget ≤ cap, lease-before-release and eventual drain after each applicable step. Add a nightly random seed. Retain seed, failing event prefix and minimized action sequence.
- [x] Run ASan/UBSan and TSan separately on the CPU/mock paths. Include a concurrent producer/cancel/poll/shutdown fixture under TSan in addition to deterministic single-owner replay.
- [x] Extend `.github/workflows/linux-arm64-ci.yml` as portable M1/M2 cases land. Run the applicable CTest labels in the debug and sanitizer presets so new cursor, loader, oracle, lifecycle and fault regressions reach CI. Run MLX cases separately on the target Mac and attach that evidence.
- [x] Green — `ctest --preset linux-arm64-asan --no-tests=error --output-on-failure -R '^T-M2-05'` and `ctest --preset linux-arm64-tsan --no-tests=error --output-on-failure -R '^T-M2-05'`. Expect zero invariant violations, leaks or sanitizer findings on valid traces and explicit detection in the negative control.
- [x] Commit replay tooling and fault fixtures. Archive seed manifests, action counts, sanitizer logs and transition digests.

**Evidence** — M2.05 records technical `PASS` on `apple-m5` and `linux-arm64`. The portable mock, finite-capacity fault injection, virtual event queue, strict versioned trace schema, owner-thread replay permits, seeded generator, minimizer and `edgellm_trace_replay` CLI are delivered with eight portable `T-M2-05.` cases (`clock`, `evidence`, `faults`, `invariants`, `minimize`, `qualification`, `replay`, `stress`), all eight required suffixes verified individually by `ci/check-m205.py` together with the merged `T-M2-01`–`T-M2-04` predecessor cases and MLX exclusion on Linux. Qualification executes 100,493 distinct eligible seeded operations per run across seeds `1801, 2003, 2004, 2005` (at least 25,000 each) with two independent regenerations, equal input and ordered-transition digests, complete lifecycle/fault coverage, and explicit dispatch accounting: 196,222 attempts = 100,493 executed + 4 typed rejections + 51,675 skipped inputs + 44,050 empty live polls reported separately (53,055 generated internal events); a 100,000-input stale-padding test executes one action and skips the rest, and a 100,001-input live pending-request poll test executes one action with 100,000 empty polls and does not qualify. The manual nightly path adds fresh seed `180120260101` with 100,242 eligible actions (200,735 distinct total; 392,264 attempts, 5 rejections, 103,632 skipped, 87,892 empty polls, 105,985 generated events). PR #113 second-round review findings are fixed in `d70e118`: empty polls are excluded from the floor; the checker tracks claimed command leases separately from transferred KV ownership with exact request and device identity, rejecting rollback after acceptance, teardown on a foreign device, fence request-generation mismatch and early accepted-write close while accepting legal pre-acceptance OOM cleanup; the trace codec and schema preserve reservation amounts, allocation capacity and proof identity with checker equivalence required across serialization; failure fixtures preserve the second-pass comparison recipe, the failing episode trimmed through the first bad observation and verified write/decode, are stored under `EDGELLM_M205_RESULTS` (nightly failures retained), and reproduce through the CLI `replay` and `minimize` outputs; an admission hook inside `Ingress::accept` measures actual in-admission overlap and holds an in-progress submit across shutdown closure with typed rejection while the serialized-submit control fails the overlap assertion on both backends, retaining owner publication audit and post-close rejection; prior-round dispatch, readiness, lease/fence, reduction, stress, fault/sink and archive checks remain enforced. macOS ARM64 debug and release (`EDGELLM_MLX=OFF`) pass the focused suite and predecessor filter with strict validation; a separate MLX-enabled macOS debug run passes predecessor device controls `T-M2-02.mlx_registration`, `T-M2-03.mlx_fence` and `T-M2-04.footprint`. Fixed-head GitHub Actions Linux ARM64 CI run [53227598313](https://github.com/skg7on/EdgeLLM/actions/runs/53227598313) at `d70e118` passes both jobs across debug, release, ASan/UBSan and TSan with zero sanitizer findings; measured qualification durations are 287 s (debug), 61 s (release), 870 s (ASan/UBSan) and 1348 s (TSan) within the 3600 s timeout. Six red controls (tasks 1, 2, 3, 5, 6, 7), a minimal synthetic witness, inventories, JUnit XML, structured summaries and environment records are preserved in raw snapshot commit `7ca530bd6b4aebc98844ec3dbe8d2a151bf0d27a` and pruned from the working tree; `artifacts/M2/M2.05/` retains `README.md`, `gate.json`, `gate-inputs.json`, `replay.json` and `stress.json`. Deviations: failure minimization and qualification exercise synthetic injected observations over real engine traces rather than crashing a process; the UTC nightly CI schedule row is `NOT_RUN` until its first scheduled execution, while the nightly path is reproduced manually; installed Qwen model capacity and Linux embedding remain M2.06/M7 work.

### M2.06 — ARM64 portability and embedding API

**Owners** A/B/C. [Issue #23](https://github.com/skg7on/EdgeLLM/issues/23) requires M2.01–05 and the M1.07 baseline. Require M1.09 for the Qwen2.5 row and M1.10 for the Qwen3-4B row. M2.01–05 and portable testing can proceed independently. Record evidence under `artifacts/M2/M2.06/`.

**Files** — `examples/embedded/main.cpp`, `apps/cli/{main,generation}.cpp`, `src/runtime/`, `backends/mlx/registration.cpp`, `cmake/{MlxTargets,PortableTargets,InstallRules}.cmake`, `cmake/EdgeLLMConfig.cmake.in`, `cmake/tests/Installation.cmake`, `tests/integration/{install_consumer.cmake,engine_parity.cpp,shutdown.cpp}`, `tests/fixtures/consumer/{CMakeLists.txt,main.cpp}`, `docs/embedding.md`.

**Interfaces** — Export M0’s `edgellm_core` as installed CMake target `EdgeLLM::core`. The public surface includes `Engine::create(EngineConfig) -> Result<std::unique_ptr<Engine>>`, `load_model(ModelConfig) -> Result<ModelHandle>` and M2.01 submission/poll/cancel/shutdown. After `shutdown(timeout)` reports timeout, caller retains the engine until drain or verified device destruction. Document controlled process termination if neither is possible.

- [ ] Register T-M2-06. Stage installation into a temporary prefix, configure a separate consumer with `find_package(EdgeLLM CONFIG REQUIRED)` and run it from outside the build tree. Assert the M1 greedy fixture matches. Delay mock fence and assert timeout preserves live handles, then retry after fence and assert zero.
- [ ] Red — `ctest --preset linux-arm64-debug --no-tests=error --output-on-failure -R '^T-M2-06'` must fail on the missing installed target or unsafe timed-out shutdown.
- [ ] Export minimal headers and relocatable target metadata. Build the Linux consumer with MLX disabled, inspect runtime dependency closure and run the tiny CPU model on native ARM64.
- [ ] Register `T-M2-06.qwen25` and `T-M2-06.qwen3` on Apple silicon. Start with a failing installed command for each real lock. Include negative controls for a substituted backend, missing text capability and mismatched KV precision. The [M2.02 device probe](../../../artifacts/M2/M2.02/README.md) and M2.03 tiny transaction cannot establish real-model execution.
- [ ] Route the [native CLI cases](M1-native-inference.md#native-cli-acceptance) through model load, submit, poll and drain. The CLI resolves and tokenizes once, submits owned IDs, then renders token events. Verify that the selected MLX profile executes every request, with FP16 KV for Qwen2.5 and BF16 for Qwen3-4B. Disable the direct path in the installed payload. Require the same IDs, UTF-8 bytes and single terminal reason as the per-model M1 control and offline oracle.
- [ ] Test zero output, EOS, length, stop and cancellation during an outstanding command. Verify no post-terminal emission, no duplicate tokens after replay, leases retained until the fence and zero live handles after drain. Reject over-budget load or dense growth before publication. Record modeled and measured peaks separately for each model.
- [ ] Add `edgellm probe` for built-in IDs and device capabilities. Expose model-specific limits and text support only after verification. Reject unsupported tuples before generation. Keep the installed tiny token-ID and text cases on both platforms. Require typed rejection of MLX requests on MLX-disabled Linux. Show submit, poll, cancel and drain in the example. Exercise 100 mock init/drain cycles and record real-device cycle counts separately.
- [ ] Green — `ctest --preset linux-arm64-debug --no-tests=error --output-on-failure -R '^T-M2-06'` and `ctest --preset macos-arm64-debug --no-tests=error --output-on-failure -R '^T-M2-06'`. Expect independent consumer execution, portable tiny parity, separate Mac MLX text and token-ID results and successful repeated teardown.
- [ ] Commit installation, CLI routing and embedding contract. Archive install/consumer logs, link inventory, parity results and drain timings.

## Exit evidence and handoff

- Produce `artifacts/M2/gate.json` with a row per mandatory lifecycle, concurrency, ledger, fault, sanitizer, Linux embedding and Mac fence/engine check. Include `id`, `required_for`, technical `status`, `evidence[]`, and a reason for missing/optional coverage. Each package directory carries environment, lock/commit, commands, seeds, timestamps and raw outcomes.
- Record `T-M2-06.qwen25` and `T-M2-06.qwen3` against distinct model and tokenizer digests, template policy, precision and actual backend. A Qwen3 failure holds its row and the combined claim. Linux, mock, tiny and direct-driver results cannot fill these rows.
- M3 consumes the immutable plan and single-command transaction, negotiated dense profile, bounded output, reservation API, replayable cursor and trace schema. M4 may build on physical leases once its own gate allows it. Keep synchronous MLX worker when fine-grained fences remain unvalidated.
- Required hardware without results is `NOT_RUN`. Deliver the API/ABI and memory/ownership ADR updates, 100k-event counts, native Linux run, Mac footprint and fence evidence for review. M2 establishes correctness and portability. Performance qualification follows in M3/M5.
