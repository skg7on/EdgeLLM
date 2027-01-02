# ADR 0005: Memory ledger and capability negotiation

- **Status:** Accepted
- **Date:** 2026-12-05
- **Work package:** M0.06
- **Owners:** Runtime (A), Backend (B), Validation (C)
- **Consumes:** ADR 0002 (MLX memory/completion), ADR 0003 (route B)
- **Supersedes:** none

## Context

Apple unified memory is one physical resource. MLX allocator counters,
Metal allocations and OS `phys_footprint` overlap; summing them double-counts.
RFC §14.3 defines a budget over tracked allocations, not an exact process
footprint. RFC §14.4 defines device/SDK capabilities intersected with a
model-specific execution profile; RFC §14.5 defines the dense and paged
execution gates those capabilities feed. M0.02 measured allocation/cache/footprint
behavior; M0.05 produced the candidate capability matrix.

## Decision

### 1. Ledger fields

`MemoryEstimate{extra_resident_bytes, extra_peak_temp_bytes,
required_free_slots, confidence_margin}` describes the incremental cost of one
admission. The ledger separately tracks:

- `charged_resident_bytes`: persistent allocations already charged.
- `reserved_incremental_peak_bytes`: simultaneous staging, old+new growth and
  scratch reserved but not yet committed.
- `slot_occupancy`: logical page/slot use from a preallocated pool. A slot is
  occupancy, not another page's worth of resident bytes.
- `retiring_bytes`: state awaiting safe reclaim; still charged.

A shared arena, mmap view or aliased tensor counts once. A page from a
preallocated pool consumes occupancy, not a second full page allocation.
Dense growth reserves the simultaneous old and new allocation. A compiled
graph cache has independent byte and count caps.

### 2. Admission predicate

Check with overflow-safe arithmetic:

```text
charged_resident
+ reserved_incremental_peak
+ new.extra_resident_bytes
+ new.extra_peak_temp_bytes
+ new.confidence_margin
<= configured_application_limit
```

and, independently:

```text
slot_occupancy + new.required_free_slots <= configured_slot_limit
```

A backend may return a larger estimate before allocation. The runtime rejects
or reduces the chunk; it never knowingly exceeds the reservation. On commit,
unused transient reservation is released and actual resident is updated. On
abort, only physically freed charges are released. Retiring state stays charged
until reclaim is proven.

### 3. Observation sources

Report MLX allocator counters, Metal/native allocations and OS `phys_footprint`
as separate observations with their own provenance. Never sum them as if they
were disjoint. Pressure handling order: disable optional overlap/speculation,
stop admission, evict inactive prefix, preempt a safe low-priority session and
replay if justified, else reject. Use hysteresis. Do not claim swap/offload
capacity on UMA and do not silently truncate attention.

### 4. Capability negotiation

Negotiation has two levels:

1. **Device/SDK**: what the pinned runtime and hardware support.
2. **Model profile**: what the loaded model, shape, layout and dtype permit.

A feature is advertised only when both levels allow it. `ellm_model_caps`
carries `state_mode`, `layout_id`, `dtype`, `max_batch`, `max_context`,
`max_query`, `page_span`, `feature_flags` and `device_memory_limit`. The
M0.06 feature bits are:

| Bit | Feature | Default |
|---|---|---|
| `ELLM_FEATURE_DENSE` | contiguous dense KV | required |
| `ELLM_FEATURE_PAGED` | physical paged KV | off |
| `ELLM_FEATURE_OPAQUE` | backend-owned opaque state | off |
| `ELLM_FEATURE_RAGGED_BATCH` | true ragged/mixed batch | off |
| `ELLM_FEATURE_SNAPSHOT` | snapshot/restore | off |
| `ELLM_FEATURE_DEVICE_SAMPLING` | on-device sampling | off |
| `ELLM_FEATURE_PREFIX_SHARING` | snapshot-based prefix reuse | off |
| `ELLM_FEATURE_TRANSACTION` | private destination and submit proof | off |
| `ELLM_FEATURE_MEMORY_REPORT` | scoped allocation/release reporting through the telemetry slot | off |

Dense, paged and opaque state are distinct tagged alternatives. They cannot be
swapped mid-session without a validated migration or replay. A required feature
that is absent fails closed with `ELLM_STATUS_UNSUPPORTED_CAPABILITY`; no silent
fallback from fused-quantized to dequantized, full attention to sliding window,
or paged to dense.

`ELLM_FEATURE_TRANSACTION` extends `submit` and `drain` with sized records
instead of adding a dispatch slot. A profile row may advertise it only when the
validated table's `provided_features` includes it; otherwise registration's
table-backed feature check rejects the session as an internal-invariant contract
violation before any model is loaded. A caller that requires it on a legacy
profile is denied at negotiation, before reservation. The transaction feature is
default off and never implied by dense state.

### 5. M0 inputs

M0.02 measured enqueue, `synchronize()` and readback separately, and recorded
MLX active/cache/clear stages against `phys_footprint`. M0.05 selected route B
and recorded the following excerpt of the capability matrix:

```json
{
  "paging_route": "B",
  "selected_cache": "dense",
  "hardware_paging_enabled": false,
  "m4_physical_eligible": true,
  "mock_paging_allowed": true
}
```

M0.06 consumes that matrix unchanged. Dense remains the delivery cache;
physical paging is default-off and M4 must qualify it separately. A route C
decision removes the physical rows and leaves logical paging available on mock.

### 6. Trust boundary

The ledger and capability decision live in the portable core. Device probes,
allocator counters and native Metal measurements live in the backend. The
backend reports facts and estimates; it does not decide admission. The core
does not read vendor pointers or count device bytes itself.

### 7. M2.02 profile selection

M2.02 implements section 4 as a pure intersection of two row sets. `probe`
returns device `ellm_model_caps` ceilings; `model_caps` returns
`ellm_profile_row` rows (caps plus an optional fixed shape). `select` validates
caller requests and every backend row, then pairs one device row with one model
row. Categorical fields (`state_mode`, `layout_id`, `dtype`, `page_span`) must
match exactly, numeric ceilings become pairwise minima, feature bits are
intersected, and `device_memory_limit` is the nonzero minimum (0 means
unspecified; two zeros stay 0). Exact batch/query constraints come from the
model row and must equal the request when nonzero. The model row also carries a
positive `vocab_size`; the merged profile keeps it, and result validation
requires one full vocabulary logits row or a sampled token inside that range.
A choice that fits no pair
is `unsupported_capability`; only then is the next caller-supplied choice on
the same backend and model tried. A malformed choice is `invalid_argument`; an
inconsistent backend row is `internal_invariant`. Nothing is clamped, rows from
different pairs are never mixed, and an I/O, probe or device failure is never
retried on another backend.

`BackendRegistry::open` runs lookup -> open ordinal 0 -> probe -> load with
sized model-source views -> model caps -> selection. The owner of the opened
device handle scopes a `BackendDomain`, so the core never includes the
backend-only handle table. Every failure unwinds the model before the device
through the allocating backend. The move-only `BackendSession` revalidates a
batch's model identity, mode/layout, batch/query ceilings and cursor
(`prior_kv + query_count <= max_context`) before any estimate, reservation or
prepare; full descriptor validation remains M2.03.

### 8. M2.04 memory-report extension and built-in support

`ELLM_FEATURE_MEMORY_REPORT` (`1u << 10`) reuses the telemetry slot to carry
three sized, tagged queries: `quote_load` (a bounded load estimate before
materialization), `changes` (ordered allocation, alias, retain, retire and
physical-release facts keyed by backing identity, preserved across failed
calls and handle close until acknowledged) and `sample` (observations with
explicit availability bits). The complete record layout, validation rules and
fail-closed rules are specified in ADR 0004 §4.3. A profile row may advertise
the bit only when the validated table provides it, and a caller requiring it
for governed execution is refused before model load when the table lacks it;
legacy registration and plain telemetry behaviour are unchanged.

Built-in support (M2.04):

| Backend | Provides | Reported facts | Observations |
|---|---|---|---|
| `mock` | `TRANSACTION`, `MEMORY_REPORT` | independent bounded live-allocation table: model/plan metadata, full replacement KV prefix, output readback, with bounded high-water counters | tracked active and peak bytes available; OS-level series unavailable |
| `cpu_ref` | `TRANSACTION`, `MEMORY_REPORT` | weights, model/plan host metadata, full replacement KV prefix, output logits, with physical release records | tracked active and peak bytes available; OS-level series unavailable |
| `mlx` | `TRANSACTION`, `MEMORY_REPORT` | modeled packed checkpoint weights, retained materialized embedding, plan metadata, capacity-sized KV candidate and selected logits readback; opaque MLX internals are a conservative documented reserved envelope | tracked active and peak bytes plus the reserved-envelope value flagged separately; OS footprint/pressure/swap unavailable in M2.04 |

`Ledger::prepare` consumes the validated change stream into physical charges;
unavailable or fabricated readings are never counted as capacity and OS
footprint, pressure and swap remain independent observations in M2.04.

### 9. M2.06 verified snapshots, physical Qwen KV capacity and probe rows

Native snapshot sources pass `<model_root>/config.json` and `<model_root>` and
are resolved by content against the embedded acquisition locks at quote and
load; existing external manifest fixtures keep the manifest path. The load
quote and the actual model allocation facts both include the packed weights,
model metadata, staging peak and the retained materialized embedding
(`vocab_size × hidden_size × element_bytes`, checked). The loader-local budget
is bounded to the quoted bytes; the engine ledger remains the authoritative
admission and approves the quote before any weight payload materialization.

The three transaction-qualified rows are tiny-GQA (FP32, 256 bytes/slot,
context 64), Qwen2.5-1.5B-Instruct (FP16, 28,672 bytes/slot, context 2,048)
and Qwen3-4B (BF16, 147,456 bytes/slot, context 2,048). Physical KV bytes use
one checked calculation
`2 × layers × KV heads × head_dim × capacity × element_bytes` for estimate,
allocation facts and physical release. A verified Qwen sequence keeps a
private fixed-capacity candidate buffer: a 128-token prefill allocates 128
slots (3,670,016 / 18,874,368 bytes) and the next decode token grows to 256
slots (7,340,032 / 37,748,736 bytes) without mutating the immutable source
prefix until the owner accepts the fenced candidate. The probe intersects the
verified model row — claiming 2,048 positions, never the 16,384 device
envelope — with the probed device rows and reports transaction availability,
KV precision and separate tokenizer/template verification.

## Consequences

- M2.04 implements the ledger and reservation reconciliation.
- M2.02 implements negotiation and fail-closed capability checks.
- M4.06 must replay the matrix with measured paged rows; it may not infer a
  capability from route B eligibility.
- Pressure tests use internal caps and mock backends; OS-wide OOM and swap are
  never success criteria.

## Evidence

- `artifacts/M0/M0.02/memory.json`, `timing.json`
- `artifacts/M0/M0.05/capability-matrix.json`, `gate.json`
- `docs/adr/0003-physical-kv.md`
- `include/edgellm/backend/abi.h` (`ELLM_FEATURE_*`, `ellm_model_caps`)
- M2.02 negotiation: `include/edgellm/backend/capabilities.hpp`,
  `src/execution/capabilities.cpp`, `include/edgellm/backend/registry.hpp`,
  `tests/conformance/capabilities.cpp` (`T-M2-02.profiles`)
