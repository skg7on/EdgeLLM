# ADR 0003: Physical KV paging route

- **Status:** Accepted
- **Date:** 2026-12-05
- **Work package:** M0.05
- **Owners:** Backend (B)
- **Consumes:** ADR 0001 (platform and pinned artifacts), ADR 0002 (MLX
  completion and API behavior)
- **Supersedes:** none

## Context

M0.02 established the completion primitive (`synchronize()`, not `async_eval`)
and the pinned MLX custom-kernel path. M0.05 must decide whether physical KV
paging can carry a persistent, guarded arena into M4, and if so which ownership
and synchronization contract it requires.

The spike uses one synthetic shape: eight physical pages, page span 16, one
layer, one KV head, one query head, head dimension 4, FP32 K and V, and a
16-byte guard before and after each 512-byte payload (544-byte stride). Table A
is `[2,5,1]` (length 32 before append, 33 after); table B is `[2,5,7]` (length
33). Position 32 maps to A's private page 1 slot 0 and B's page 7 slot 0; a
reversed permutation (`A=[5,2,7]`, `B=[5,2,1]`) swaps the shared pages and
tails. Cache identity, model-shaped multi-layer attention, the scheduler, radix
sharing and release enablement are outside this package.

Host: Apple M5, 10 CPU cores, 10 GPU cores, 32 GiB unified memory, macOS 27.2.1
(26B131, Darwin 27.2.0), Metal 4, Apple clang 21.0.0, CMake 4.2.3, Ninja
1.13.2, MacOSX 27.2 SDK, deployment target 26.0, Command Line Tools only. MLX
0.30.5 at `adcbb91a9e238e0ede1b41bf032dbbfe15788728`; `libmlx.dylib`
`fbf4efd8…`, `mlx.metallib` `0cc85547…`.

## Decision

**Route B is selected.** EdgeLLM will carry a backend-owned Metal arena with a
bounded, tested bridge to MLX. Dense remains the selected cache and hardware
paging stays default-off; route B makes M4.01–M4.02 physical paging eligible
for investigation, not release-enabled.

### 1. Route A (MLX custom kernel) does not qualify

`fast::metal_kernel` links and a control kernel returns `{3,5,7}`. The pinned
generator declares every input read-only; a fresh child process that writes an
input fails shader compilation with `read-only variable is not assignable`
(`mlx/backend/metal/kernels/utils.h:448:12`). The API accepts output shapes and
dtypes only, and every output is allocated by MLX. There is no documented
parameter for a caller-owned persistent arena or output, so A cannot make a
bounded private write with retained ownership. All A checks other than the
failed API/ownership preflight are `NOT_RUN`; A is not a candidate for M4
unless MLX later exposes a supported persistent-storage extension.

### 2. Route B ownership and synchronization contract

- **Producer direction (MLX → Metal).** MLX computes Q and new K/V on the GPU
  into page-aligned arrays (16 KiB allocations whose first elements carry the
  values). Metal wraps those allocations with
  `newBufferWithBytesNoCopy` (shared, hazard-untracked) and reads Q or scatters
  K/V into the arena. No host bounce occurs.
- **Consumer direction (Metal → MLX).** Metal writes the attention output into
  page-aligned staging owned by the probe. MLX wraps the staging with
  `allocator::make_buffer` and a buffer-backed `array`; a null wrapper is a
  hard failure. The array's deleter calls `allocator::release` only after the
  MLX consumer has materialized and synchronized.
- **Ordering.** One submission owner. MLX producer `eval` +
  `synchronize()` → Metal encode/commit → `waitUntilCompleted()` with a checked
  status → MLX consumer `eval` + `synchronize()` → release. Enqueue is never
  treated as completion.
- **Lifetime.** A page lease is charged until the Metal fence is observed.
  Reuse is rejected while a lease is pending, rejected before the fence, and
  rejected while the logical owner handle is held. A new generation and a new
  sentinel are observed after recycling. A missing fence quarantines the page
  until a verified drain. An injected write failure suppresses publication and
  invalidates the page until an explicit reinitialization. Each permutation
  completes 64 recycle cycles.

### 3. Traffic envelope

For a fixed private append and 33-token direct attention, route B performs 64
logical GPU bridge bytes per transaction (16 Q, 32 K/V, 16 output) and a
32-byte scatter. Host KV transfer, dense gather and arena-sized copy are zero
at 8, 512 and 8,192 resident pages. Metadata and scratch stay constant across
capacities (route B `48/0`, control `96/16`). The largest arena is 4,456,448
bytes, under the 32 MiB probe-allocation cap. The MLX consumer wrapper is a
constant 16 KiB page allocation per transaction; it is an ownership wrapper,
not an arena copy, and is recorded separately. The arena device address is
stable across repetitions and 128 lifetime recycles. Process `phys_footprint`
and the MLX peak counter are reported independently of allocator totals.
Deliberate gather, arena clone and host-read controls are accounted (1,056
bytes, the full guarded arena, and 32 bytes respectively).

### 4. Capability matrix

The candidate matrix at `artifacts/M0/M0.05/capability-matrix.json` records
`paging_route=B`, `selected_cache=dense`, `hardware_paging_enabled=false`,
`m4_physical_eligible=true`, `mock_paging_allowed=true`. The later M0.06 gate
and M7 support matrix consume this as input. M4 may use mock paging
immediately and may investigate physical paging under the bridge contract;
no release profile enables hardware paging by default.

## Consequences

- M4.01–M4.02 may proceed on mock and may branch into physical paging with the
  route B bridge. The bridge must remain bounded: no arena-sized copies, no
  host KV bounce, and explicit completion on both API domains.
- The core must not expose MLX or Metal types. The arena and bridge stay behind
  the backend target; the portable fixture and oracle build with
  `EDGELLM_MLX=OFF`.
- `allocator::make_buffer` is a no-copy wrapper only for page-aligned memory.
  The backend must allocate page-aligned staging and fail closed on a null
  wrapper. Small MLX arrays are not page-aligned and must not be wrapped.
- Route A is recorded as failed, with the exact shader diagnostic. It must not
  be re-advertised without a new supported extension surface.
- `xctrace` remains `NOT_RUN` because only Command Line Tools are installed.
  GPU capture uses `MTL::CaptureManager` with `MTL_CAPTURE_ENABLED=1`; encoder
  labels provide attribution. Capture bundles are not committed.
- Model-shaped attention, multi-layer K/V, radix sharing, snapshot restore,
  cross-process sharing and throughput remain out of scope. Route B is not a
  release qualification.

## Evidence

- `artifacts/M0/M0.05/README.md`
- `artifacts/M0/M0.05/gate.json`, `capability-matrix.json`,
  `environment.json`
- `artifacts/M0/M0.05/sentinels.json`, `ordering.jsonl`,
  `capacity-sweep.jsonl`, `trace-reference.json`
- `artifacts/M0/M0.05/red-evidence.md`
- `artifacts/M0/M0.05/probe-A-direct.json`,
  `probe-B-direct.json`, `probe-B-lifetime.json`, `probe-B-scale.json`
- `spikes/paged_kv/`, `tests/integration/paged_spike.cpp`,
  `tests/integration/paged_gate_contract.py`, `tools/gates/m0_05.py`
- `docs/implementation/detailed/M0-feasibility.md` (M0.05)
