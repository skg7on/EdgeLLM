# ADR 0004: Execution ownership and cursor semantics

- **Status:** Accepted
- **Date:** 2026-12-05
- **Work package:** M0.06
- **Owners:** Runtime (A), Backend (B), Validation (C)
- **Consumes:** ADR 0001 (platform), ADR 0002 (MLX completion), ADR 0003
  (physical KV route)
- **Supersedes:** none

## Context

RFC 0.2 §14.1, §14.2 and §14.7 define cursor, transaction, lease and error
semantics. M0.01-M0.05 produced the installed build, the operator/completion
matrix, the model locks, the benchmark locks and the route B paging decision.
M0.06 must turn those measured contracts into one internal ownership contract
that M2 can implement without inventing a second state machine.

## Decision

### 1. Cursor and frontier

`Cursor{prompt_len, history_len, committed_kv, emitted}` is the only mutable
per-request progress record. Invariants:

- `0 <= committed_kv <= history_len`.
- `history_len` includes a sampled token whose KV may still need processing.
- `emitted` never decreases and never repeats an output event.
- Preemption preserves `history_len` and `emitted`; it may reset
  `committed_kv` only with an explicit replay state.

Worked example: prompt of five tokens, chunks 2/2/1.

| Step | Query tokens | Cursor after step | Output |
|---|---|---|---|
| prefill chunk 1 | positions 0-1 | `C=2, H=5, emitted=0` | none |
| prefill chunk 2 | positions 2-3 | `C=4, H=5, emitted=0` | none |
| prefill chunk 3 | position 4 | `C=5, H=5, emitted=0` | none |
| sample first token | none | `C=5, H=6, emitted=1` | token at position 5 |
| decode next | position 5 | `C=6, H=7, emitted=2` | token at position 6 |

Replay resumes from `committed_kv`, never from `history_len`. The replay
frontier samples only when the next new output is due. A terminal request
(max length or EOS) schedules no further work. Empty prompts follow the model
recipe's explicit reject-or-BOS policy.

### 2. Handle ownership

`ellm_handle` is a 64-bit tagged value:
`[kind:4][owner:8][generation:20][index:32]`. Zero is invalid.

- `kind` is one of device, model, arena, sequence, reservation, plan, event or
  result.
- `owner` scopes the handle to one device/model/arena.
- `generation` rejects a stale handle after slot or page reuse.
- Handles are never dereferenced in portable code; they name backend-owned
  objects through typed read/release operations.

A wrong-kind or wrong-owner handle is `ELLM_STATUS_INVALID_ARGUMENT`, not a
retryable failure. A stale generation is also `INVALID_ARGUMENT`. A driver
failure after acceptance is a completion error and keeps its state leased.

### 3. Transaction and lease lifetime

The transaction is `Reserve -> Prepare -> Submit -> Completion -> Commit/Abort`.

| Phase | Lease state | Portable mutation |
|---|---|---|
| Reserve | logical pages/slots and bytes charged | none published |
| Prepare | plan owns immutable metadata and scratch | expected cursor/epoch recorded |
| Submit | accept increments leases before transfer | no published mutation |
| Completion | leases held until a real fence | match key/epoch, process once |
| Commit | verified cursor advance | publish pages and emit once |
| Abort | release only physically freed charges | suppress emission |

Rules:

1. Submit acceptance is not computation success. `async_eval` return is not a
   fence; MLX materialization plus `synchronize()` is the conservative fence.
2. A rejected submit returns with no outstanding work or an explicit
   quarantined event. It never silently keeps a lease.
3. A missing or unproven fence quarantines state and stops admission of that
   state class; it does not free pages.
4. Cancellation changes the logical lifecycle immediately but physical release
   waits for the fence.
5. Device loss keeps every affected lease charged until context destruction is
   verified safe. Shutdown reports timeout rather than freeing live resources.
6. A completion is resolved exactly once. A duplicate stale completion is
   ignored only when its matching lease was already resolved; otherwise it is
   an internal invariant failure.
7. Plan metadata is owned by the plan, not a span into mutable request
   vectors, and survives until completion or abort.
8. An accepted submit writes its new dense state into an empty private
   destination named by the plan transaction, never into the source sequence.
   The source advances only when the owner publishes the replacement after a
   real fence; a held, discarded or failed candidate leaves it intact.
9. Only a documented pre-transfer failure with an explicit no-work proof and a
   zero event permits rollback. An exception after a possible transfer, a
   malformed or foreign event handle or any missing proof is unproven: the plan,
   destination and charge stay live until verified teardown.
10. The event handle is validated for kind and owner before ownership is
    adopted, because adopting a wrong-kind same-owner handle would release it.
    The backend binds the event to its plan and destination so the command
    remains reachable even when the caller loses the event output.

The poll call status is authoritative. A pending or timeout call grants no
completion proof even when terminal-looking bytes remain in the completion
record; the core normalizes such a call to pending and does not adopt its
result. A terminal OK envelope is adopted once and read against the original
batch, including when a negative operation status carries a state disposition.
A pending envelope with a result, an error envelope with a result, or a
completed envelope with a nonterminal operation status is contradictory and
fails closed. The result, event, plan and backend reservation close child-first
before a sequence is discarded; an unclosed child keeps every parent and its
charge live.

The mock event script is the deterministic reference: pending is reported
first, then one terminal `ok` or `error`; later polls repeat the terminal
result. A script that ends without a terminal event fails closed with
`internal_invariant`; pending is never treated as success. `MockEventStream` in
`include/edgellm/backend/mock_events.hpp` is the M0.06 implementation of that
protocol. M2.05 may extend the script but must preserve pending-not-success and
terminal-once behavior.

### 4. Descriptor rules

Every versioned descriptor begins with `ellm_header{abi_version,
struct_size}`. `ellm_check_header` rejects a different major version, a
structure smaller than the caller's expected size, or a null pointer. All
outputs are caller-allocated; a backend may copy a descriptor or retain a
lease, but may not read caller pointers after release.

The M0.06 descriptors are `ellm_estimate_desc`, `ellm_prepare_desc`,
`ellm_submit_desc`, `ellm_poll_desc`, `ellm_result_item/ellm_result_desc` and
`ellm_release_desc`. They contain no backend tensor pointers. `ellm_result_item`
carries the per-item `{request, epoch, processed_count, state_disposition}` and
a tagged selection handle. Poll status is distinct from completion status and
from the operation error.

### 4.1 M2.02 draft dispatch table

ABI 1.1 gains the complete backend dispatch table `ellm_backend_api`. Every
entry returns `ellm_status` and takes a pointer to a const, header-first
operation descriptor with caller-provided output pointers. The first fifteen
slots (`open_device` through `drain`) are required;
`ELLM_BACKEND_API_V1_REQUIRED_SIZE` measures the prefix through the first
optional slot. The trailing `snapshot`, `share`, `copy`, `rollback` and
`device_sampling` slots are optional: they are present only when the table's
`header.struct_size` covers them and the matching feature bit is advertised.
The table reuses the M0.06 `estimate`, `prepare`, `submit`, `poll` and
`release` descriptors unchanged. The 1.1 draft extends `ellm_profile_row` with
two trailing words, `vocab_size` and `reserved`; `vocab_size` must be positive
and names the model vocabulary a result selection is validated against later.
The `ellm_model_caps` layout is unchanged.

`BackendDescriptor` owns a validated copy of the table. Registration rejects a
wrong major version, a prefix shorter than the required size, a missing
required slot, an unknown feature bit, or a feature bit whose optional slot is
absent (and the reverse) with `abi_mismatch`, leaving the registry unchanged.
A larger compatible minor is accepted: at most `header.struct_size` bytes are
copied after zero-initialization, unknown tail bytes are never read or
retained, and mutating the source table after registration cannot change the
stored copy. The new fixed constants are `ELLM_DTYPE_*`, `ELLM_LAYOUT_*` and
`ELLM_FEATURE_{COPY,ROLLBACK}`.

`backends/common/abi_guard.hpp` wraps C entry points: `guard_thunk` maps
`std::bad_alloc` to `resource_exhausted` and any other exception to
`internal_invariant`, `normalize_status` rejects undocumented status values,
and `api_field_present` checks an optional field against the declared byte size
before it is inspected. No existing struct field or layout changed.

### 4.2 M2.03 transaction extension

`ELLM_FEATURE_TRANSACTION` (`1u << 9`) extends the existing `submit` and
`drain` operations without adding a dispatch-table slot or changing the
1.1 base layouts, the 136-byte required prefix or any existing slot offset. A
table advertises it in `provided_features`; a profile row may advertise it only
when the table does, and a request that requires it fails negotiation on a
legacy profile before reservation.

The extended records embed the base record as their first member, so the caller
passes the base member's address and declares the full record size in
`base.header.struct_size`. A backend checks the size, tag, reserved word and
output pointers before reading the tail.

| Record | LP64 size | Tag | Outputs |
|---|---|---|---|
| `ellm_tx_submit_desc` | 48 | `ELLM_TX_SUBMIT` | `candidate`, `outcome_out` |
| `ellm_tx_teardown_desc` | 40 | `ELLM_TX_TEARDOWN` | `destroyed_out` |

The submit outcome is one of `ELLM_TX_UNPROVEN`, `ELLM_TX_NO_WORK` or
`ELLM_TX_ACCEPTED`, defaulting to unproven before any work. An unextended submit
is rejected (`unsupported_capability`) rather than writing into the live source.
A plain drain stays nondestructive; only an explicit teardown request reports
whether a quarantined context was destroyed. The C++ core maps these to
`execution::SubmitOutcome = std::variant<RejectedNoWork, AcceptedEvent,
Unproven>`; only `AcceptedEvent` owns a validated event handle.

### 4.3 M2.04 memory-report extension

`ELLM_FEATURE_MEMORY_REPORT` (`1u << 10`) extends the existing telemetry slot
without adding a dispatch-table slot or changing any existing record or offset.
The caller passes the address of `ellm_memory_report_desc.base` (an
`ellm_telemetry_desc`) and declares the full `ellm_memory_report_desc` size in
`base.header.struct_size`. A legacy telemetry call declares exactly
`sizeof(ellm_telemetry_desc)` and reaches the original operation unchanged; a
declared size between the two is a malformed partial extension and is rejected.
The tag selects one of three queries, and `reserved` must be zero.

| Query | Inputs | Output |
|---|---|---|
| `quote_load` | the sized model source on an open device | an `ellm_memory_estimate` before materialization |
| `changes` | an acknowledged serial and an output buffer/capacity | ordered allocation lifecycle records since that serial |
| `sample` | none | one observation record with availability flags |

Every change record carries a strictly increasing per-device `serial`, the
device lifetime, the owning subject handle and its load or step serial, the
physical backing identity `(domain, arena, index, generation)`, the class
(W/K/X/H/A), the byte capacity and a zero `reserved` word. Kind is one of
allocation, alias, retain, retire or physical release. A backend preserves
changes across failed calls and after a subject handle closes until the caller
acknowledges them; `changes` preflights the output capacity, refuses
truncation without modifying the log, and fails closed if bounded-log overflow
dropped an unacknowledged serial. `sample` marks each observation available
only when that backend actually maintains it; unavailable values are zero and
never fabricated from aggregate counters. The built-in mock and CPU reference
backends maintain an independent live-allocation table with bounded
high-water counters; MLX reports its modeled weights/KV/logits terms and
exposes the opaque execution envelope separately through the
reserved-envelope availability bit.

A profile row may advertise the feature only when the validated table provides
it. A caller that requires it for governed execution is refused with
`unsupported_capability` before `load_model` when the table lacks the bit;
legacy registration and plain telemetry remain unchanged. The portable
`MemoryReport::from(const ellm_memory_report_desc&)` validates the descriptor
size, tag, reserved fields, pointer/count pairs, device owner, backing
generation and monotonic serial order before copying effects into bounded
owned storage. LP64 sizes are `ellm_memory_change` 88, `ellm_memory_sample`
96 and `ellm_memory_report_desc` 88 bytes.

### 4.4 M2.06 embedded engine shutdown ownership

`Engine::shutdown(timeout)` closes admission and wakes blocked readers
immediately, but a shutdown timeout is not a release. While an accepted command
is still pending a real fence, the engine, its worker, every physical identity
(device, model, source, destination, plan, event and grant) and every ledger
charge remain live. The timeout returns `StatusCode::timeout` to the caller and
leaves the engine in `closing`; the owner thread keeps retrying the drain.

The caller owns retry:

1. Retain every object needed for a retry: the engine, the worker thread and
   every outstanding handle and charge. Do not detach the reader, force-free
   backend resources or replay the request transparently.
2. Remove the blocking condition (for example release the held fence and drop
   any consumed request handle), then call `shutdown` again. Completed retries
   are idempotent: repeated calls join once, release each model/device handle
   exactly once in model-before-device order, and return success.
3. If neither a completed drain nor verified context destruction can be
   achieved, stop admitting service and terminate the process under
   supervision without unwinding live backend resources. A plain drain is not
   destruction proof; a missing or lost fence keeps its work quarantined until
   verified teardown.

The public embedding engine preserves the M2.03 drain logic; `T-M2-06.shutdown`
holds an accepted command at the mock poll barrier across two timed-out
shutdown calls and proves the seven live identities and charges are unchanged
before the retry drains to zero.

### 5. M2 and M6 ownership

| Item | M0.06 locks | M2 may change | M6 freezes |
|---|---|---|---|
| Status values | numeric values and sign convention | add internal-only values before freeze | complete public enum |
| Handle encoding | bit layout, zero invalid | add kinds if needed | public handle semantics |
| Descriptors | header-first layout, typed fields | add fields before freeze; may rename internal helpers | offsets and function table |
| Transaction | phase names and lease rules | implement, add telemetry | public state transitions |
| Mock events | pending -> terminal protocol | extend scripts | SDK conformance behavior |
| Function table | not defined here | complete table | exported v1 table |

The ABI remains draft at major 1, minor 1. M2 must not ship a public header
claim; M6 publishes the authoritative frozen header.

### 6. Trust boundary

The portable core owns cursors, leases, admission and metadata. The backend
owns device state, streams, fences and physical pages. MLX and Metal types stay
private to the Apple backend; the route B bridge stays behind the backend
target. The core never receives a vendor tensor pointer and never infers a
completion from enqueue.

## Consequences

- M2.01-M2.06 implement this contract and may add internal fields.
- M4.01/M4.03 reuse the handle generation and lease rules for pages.
- M6.01 freezes the public names, values and offsets; changes after M6 require
  a new ABI version.
- A missing fence is a safety event, not a performance event; the quarantine
  path must be tested with the mock backend before any hardware path relies on
  it.

## Evidence

- `artifacts/M0/M0.02/timing.json`, `memory.json`, `trace-reference.json`
- `artifacts/M0/M0.05/gate.json`, `ordering.jsonl`, `sentinels.json`
- `include/edgellm/backend/abi.h`, `include/edgellm/types.hpp`,
  `include/edgellm/backend/mock_events.hpp`
- `tests/conformance/abi_contract_c11.c`, `tests/conformance/abi_contract_cpp.cpp`,
  `tests/conformance/mock_events.cpp`
- M2.02 draft table: `include/edgellm/backend/registry.hpp`,
  `src/execution/registry.cpp`, `backends/common/abi_guard.hpp`,
  `tests/conformance/registry.cpp`, and `tests/conformance/abi_c11.c`
  (T-M0-01 smoke and T-M2-02 table recompilation)
