# M0.05 Physical KV Paging Route Implementation Plan

> **For agentic workers** Use `superpowers:executing-plans` or `superpowers:subagent-driven-development` to execute the tasks. Track each step with its checkbox.

**Goal** Determine which physical KV storage route EdgeLLM can carry into M4 by measuring correctness, ownership, completion and data movement on the nominated Mac.

**Architecture** Put the synthetic fixture and dense CPU oracle in a portable test. Run the same fixture through a native spike that uses a physical page table for GPU reads and private-slot writes. Decide A, B or C from route-specific evidence and publish the result in ADR 0003 and the candidate capability matrix.

**Tech stack** C++20, Metal Shading Language, metal-cpp, pinned MLX C++, CMake/CTest and offline Python standard library for evidence validation.

**Spec** [Issue #9](https://github.com/skg7on/EdgeLLM/issues/9) · [M0.05 work package](../../implementation/detailed/M0-feasibility.md#m005--decide-whether-direct-physical-paging-is-feasible) · [RFC 0.2 §14](../../design/draft/02-detailed-architecture.md#14-rfc-02-implementation-contracts-normative-design) · [ADR 0002](../../adr/0002-mlx-api.md) · [M4 handoff](../../implementation/detailed/M4-paged-radix.md).

## Entry conditions and scope

- Owner B (backend/device). The dependency is M0.02. The planning baseline is `88d4cc068004b8c0dfd095e84777fd3c629c3756`, which contains ADR 0002 and the predecessor evidence. Use the MLX `v0.30.5` C++ pin `adcbb91a9e238e0ede1b41bf032dbbfe15788728` and the checked library and metallib digests. No model or tokenizer snapshot is needed for this synthetic fixture. [Native dependency lock](../../../cmake/dependencies.lock.json) · [M0.02 evidence](../../../artifacts/M0/M0.02/README.md).
- Qualify on the nominated Apple M5/M5 Pro. Record the exact device, GPU cores, RAM, macOS build, SDK, Xcode/CLT, compiler, power mode and capture tooling. Use one submission owner and the conservative completion primitives from ADR 0002. Treat enqueue and timeout as pending. Keep pages, metadata, buffers, graphs and results leased until the relevant device work completes.
- Keep Metal and MLX dependencies in the native spike and its tests. Keep the portable test buildable with `EDGELLM_MLX=OFF`. Keep the spike out of installed runtime targets and put any Python behind the offline evidence check. Use the repository's worktree and license rules. [Worktree rules](../../../.claude/rules/worktree-isolation.md) · [Source headers](../../../.claude/rules/license-headers.md).
- The deliverable is a feasibility decision for one synthetic shape. Runtime paging, model/layout negotiation, the scheduler, radix sharing, throughput qualification and release enablement belong to their existing work packages. Dense remains the selected delivery path in this package. An A/B result authorizes the corresponding M4 investigation, with hardware paging default-off until separately qualified. C allows M4.01–02 on mock and blocks M4 hardware work.

## File map

| Files | Responsibility |
|---|---|
| `spikes/paged_kv/fixture.hpp`, `tests/integration/paged_spike.cpp` | Fixture constants, standalone CPU dense oracle and guard/ownership assertions. The test source also drives the native probe under a private target definition. |
| `spikes/paged_kv/arena.hpp`, `spikes/paged_kv/arena.cpp` | Spike-only probe interface, native Metal control, guarded allocations, route dispatch, command leases and evidence counters. |
| `spikes/paged_kv/page_write.metal`, `spikes/paged_kv/direct_read.metal` | Scatter one private slot and compute Q=1 attention via physical addresses. |
| `spikes/paged_kv/mlx_extension.cpp`, `spikes/paged_kv/metal_bridge.cpp` | Bounded A/B adapters. Retain small preflight results or an unavailable path if pinned APIs/tooling block an adapter. |
| `CMakeLists.txt`, `tests/integration/paged_gate_contract.py`, `tools/gates/m0_05.py` | Register portable and native cases in the existing root CMake file, and validate the package evidence and candidate matrix offline. |
| `docs/adr/0003-physical-kv.md`, `docs/implementation/detailed/M0-feasibility.md` | Record the measured route, consequences and work-package closeout with evidence links. |
| `artifacts/M0/M0.05/` | Store commands and environment, red evidence, raw comparisons, ordering/reuse and traffic records, capture references, `gate.json` and `capability-matrix.json`. |

## Fixture and pass criteria

| Field | Fixed test input or assertion |
|---|---|
| Layout | 8 physical pages, page span 16, one layer, one KV head, one query head and head dimension 4. FP32 K and V, with `K[4]` followed by `V[4]` per token. Use a 16-byte guard before and after each 512-byte page payload, for a 544-byte physical stride. |
| Mapping | A `[2,5,1]`, valid length 32 before append and 33 after. B `[2,5,7]`, valid length 33 throughout. For zero-based position 32, A writes page 1, slot 0, and B reads page 7, slot 0. Repeat with A `[5,2,7]`, B `[5,2,1]` to exercise swapped shared pages and tails. |
| Sentinels | At page `p`, slot `t`, lane `d`, seed `K = p/16 + t/128 + d/32` and `V = p + t/32 + d/128` using real division. Use guard words `0xa5a5a5a5` before and `0x5a5a5a5a` after each page. The first value lane at position 32 is initially 1 for A and 7 for B. The contiguous fault reads page 2 at that position and yields 2, even though A uses page 1. |
| Append | Write K `{-0.75, 0.625, -0.5, 0.375}` and V `{11.125, -7.25, 5.5, 13.75}` at A[32]. The changed-word set must be exactly the eight FP32 words of that slot. Require byte equality for B's tail, the two shared pages, the rest of the private page, unused pages and every guard. |
| Oracle | Query `{0.5, -0.25, 0.125, 0.75}`. The test independently concatenates valid K/V slices from the explicit expected physical page order into dense vectors. Compute scaled dot-product attention with scale `1/sqrt(4)`, max-shifted softmax and FP64 reduction. Require finite GPU output and per-lane `abs(actual - expected) <= 1e-5 + 1e-5 * abs(expected)`. Check old A (32), new A (33) and B (33) against their respective dense references. For the first mapping the oracle lane-0 anchors are `3.816321321`, `3.973954525` and `3.921428234`, each within `1e-8` of the FP64 reference. |
| Traffic | Measure resident capacities of 8, 512 and 8,192 pages independently. Hold the same three-entry lookups, 32-to-33 append, payload and output shape fixed. The scatter writes 32 bytes. Measured host KV transfer, arena replacement, full-context gather and arena-sized copy must each be zero. Allow at most 64 logical bytes of GPU bridge copies per transaction (48 for Q/K/V and 16 for output). Account for metadata and scratch separately and require their per-append bound to stay constant across capacities. |

The FP32 layout, comparison tolerance, arena capacities, bridge budget and repetition counts below are spike parameters chosen for reproducibility. They establish the measured envelope of the spike.

## Review focus

| Failure case | Owning test |
|---|---|
| A contiguous reader appears plausible, or the tail is read past the committed length | Task 1 contiguous control and poisoned masked slot, Task 2 native parity |
| A private append corrupts shared state, the sibling, a neighboring slot or a guard | Task 1 byte-diff mutation tests, Task 2 native byte diff |
| A dropped caller reference or ambiguous completion lets a page be recycled early | Task 3 pending and quarantine controls |
| Positive parity hides a CPU bounce, dense gather or capacity-proportional allocation | Task 4 traffic controls |
| A skipped device row, partial capture or Metal-only result selects A/B | Task 5 decision and evidence mutations |

## Task 1 · Register the red fixture and independent dense oracle

**Files** `spikes/paged_kv/fixture.hpp`, `tests/integration/paged_spike.cpp`, `CMakeLists.txt`.

**Interfaces** Define `PageTable = std::array<std::uint32_t, 3>`, `TokenKv` with two `std::array<float, 4>` members, and `build_fixture(std::uint32_t capacity) -> Fixture`. `Fixture` contains the initial guarded bytes, the tables and the fixed query and append vectors. In the test translation unit use `dense_oracle(std::span<const TokenKv>, const std::array<float, 4>&) -> std::array<double, 4>` and `changed_words(std::span<const std::byte>, std::span<const std::byte>) -> std::vector<std::size_t>` to report physical word offsets. Keep the oracle's explicit page slices separate from the shader and host mapping logic.

- [ ] Register portable `T-M0-05.fixture` using the existing CTest root. Supply a contiguous-index stub to the direct test driver. Assert `read_a32.v[0] == 1`, `read_b32.v[0] == 7`, then assert the old/new A and B dense rows, the exact changed-word set and unchanged guards. Include a reversed mapping, `valid_len=32` with a poisoned slot 32, an out-of-range page, and a write into a shared page. Bounds and privacy violations must fail before dispatch.
- [ ] Configure and build `macos-arm64-debug`, then run `ctest --preset macos-arm64-debug --no-tests=error --output-on-failure -R '^T-M0-05[.]fixture$'`. Preserve the first failing comparison (`expected 1, observed 2`) and command under `artifacts/M0/M0.05/red-evidence.md`.
- [ ] Implement the deterministic byte fixture, test-only CPU direct model and independent oracle. Re-run the fixture and expect a pass. Keep the bad contiguous read and extra-write mutations as controls that the fixture explicitly detects.
- [ ] Checkpoint the named red evidence and portable fixture.

## Task 2 · Prove direct GPU addressing and private writes on Metal

**Files** `spikes/paged_kv/{arena.hpp,arena.cpp,page_write.metal,direct_read.metal}`, `tests/integration/paged_spike.cpp`, `CMakeLists.txt`.

**Interfaces** Build `edgellm-paged-kv-probe` with the existing MLX executable helper under `EDGELLM_MLX AND EDGELLM_TESTS`. Expose `--route metal-control|A|B --case direct|lifetime|scale --kernel-dir DIR [--out DIR] [--trace ABSOLUTE.gputrace]`, with `--trace` used for `scale` runs. Use `run_probe(const ProbeOptions&) -> ProbeResult` for the native cases. `ProbeResult` carries the verdict, case records and failure or skip reason. Map successful verification to exit 0, measured failures to nonzero and unavailable prerequisites to 77. Invalid options are usage errors.

- [ ] Register native `T-M0-05.metal_control` with labels `integration;mlx` and `SKIP_RETURN_CODE 77`. Compare GPU lanes and bytes to Task 1. With the write disabled, the output must fail at A[32] or the eight-word diff. Save that device red result if the target can run it.
- [ ] Use Metal `newLibrary` from source for the control, and copy the shader sources into the build tree for reproducible invocation with CLT. In `page_write`, compute `page_table[position / 16]` and `position % 16`, then write only the eight words of the validated private slot. In `direct_read`, map every `t < valid_len` through the table and load K/V at that physical offset. Use a two-pass max-shifted reduction for this Q=1 fixture. Keep gather, arena readback and guards inspection in the test snapshot instrumentation outside the measured command interval. [Metal source library API](https://developer.apple.com/documentation/metal/mtldevice/makelibrary%28source%3Aoptions%3A%29).
- [ ] Encode scatter → attention on ordered encoders with tracked hazards for the native arena. Complete the command buffer with `waitUntilCompleted()` and inspect its status before exposing results. Record allocation identity before and after repeated writes on the same arena. A failed command retains its error text and produces no successful case row. [Metal command completion](https://developer.apple.com/documentation/metal/mtlcommandbuffer/waituntilcompleted%28%29).
- [ ] Rebuild and run `ctest --preset macos-arm64-debug --no-tests=error --output-on-failure -R '^T-M0-05[.](fixture|metal_control)$'`. Expect finite parity and the exact byte diff for both mappings on a usable device. Record a Metal-only pass as a control. Checkpoint the probe and results.

## Task 3 · Evaluate route A and route B and prove storage lifetime

**Files** `spikes/paged_kv/{arena.hpp,arena.cpp,mlx_extension.cpp,metal_bridge.cpp}`, `tests/integration/paged_spike.cpp`, `CMakeLists.txt`.

**Interfaces** Route adapters implement `run_mlx_extension(const ProbeOptions&) -> ProbeResult` and `run_metal_bridge(const ProbeOptions&) -> ProbeResult`. Each records stream/queue, submission ID, monotonic event sequence, page/generation, logical owner drop, observed fence and reuse result. Register `T-M0-05.mlx_extension` and `T-M0-05.metal_bridge` for `--case direct`, and their `_lifetime` counterparts for `--case lifetime`. Use the control’s labels and skip semantics. Keep the lifetime cases injectable through the test driver so an unresolved fence can be exercised without wedging the GPU.

- [ ] Add `old_reader_holds_generation`, `failed_write_blocks_publication` and `ambiguous_completion_quarantines` assertions. Enqueue an old-epoch read, drop the caller's handle, and attempt reuse while the lease is pending. A held-reader test seam delays observation of the real fence; the reclaim attempt rejects while pending and succeeds after the actual fence and final-owner drop. The recycled index has a new generation and returns the new sentinel while the old result still agrees with its oracle. Inject a write-stage failure and a separate missing-fence observation. The first suppresses publication and invalidates the affected state if partial writes cannot be ruled out. The second retains all affected leases and prevents reuse until a verified drain. Run these cases for both permutations and 64 reuse cycles per available route.
- [ ] Preflight A using the pinned extension guide, exported symbols and an actual minimal linked dispatch. Stock `fast::metal_kernel` provides a functional control: the pinned generator makes inputs `const`, and its GPU implementation allocates unbound outputs. A needs a documented ownership path for persistent extension-managed storage, explicit encoder/resource registration, bounded writes and retained roots. Trace a supported primitive or record the exact API, link, compiler or lifetime blocker. Exercise an older lazy consumer and a new consumer without exposing mutable arena state as an ordinary MLX input. Materialize the write marker and attention result, synchronize the owning MLX stream and only then release leases. The unexported `Fence` from M0.02 supplies no completion signal. [Pinned extension guide](https://github.com/ml-explore/mlx/blob/adcbb91a9e238e0ede1b41bf032dbbfe15788728/docs/src/dev/extensions.rst) · [Pinned JIT kernel implementation](https://github.com/ml-explore/mlx/blob/adcbb91a9e238e0ede1b41bf032dbbfe15788728/mlx/backend/metal/custom_kernel.cpp).
- [ ] If A fails or cannot run the API, parity or lifetime preflight, continue with B. If A passes those checks, run Task 4 for A first and return to B only if A’s traffic or attribution check remains open. Use the persistent Metal arena from Task 2 and a bounded bridge for Q/new K/V into Metal and attention output back to an MLX consumer. Probe page-aligned, externally owned shared staging through Metal bytes-no-copy and MLX `allocator::make_buffer`, using an explicit deleter and buffer-backed array to fail closed on a null wrapper. The staging memory is distinct from the arena. A pinned MLX encoder must populate the outbound staging on the GPU. Bind/wrap bytes via verified public APIs and prove producer-to-consumer visibility in both directions. A shared pointer value or a Metal-only dispatch cannot qualify the bridge. Record exact API and symbol availability. [Pinned MLX allocator contract](https://github.com/ml-explore/mlx/blob/adcbb91a9e238e0ede1b41bf032dbbfe15788728/mlx/allocator.h) · [Metal no-copy buffer API](https://developer.apple.com/documentation/metal/mtldevice/makebuffer%28bytesnocopy%3Alength%3Aoptions%3Adeallocator%3A%29).
- [ ] Serialize the B handoff on one submission owner and verify both wrappers use the nominated device. The pinned MLX Metal allocator creates shared buffers with untracked hazards, so the cross-API handoff depends on the explicit completion boundaries and the visibility test. [Pinned Metal allocator](https://github.com/ml-explore/mlx/blob/adcbb91a9e238e0ede1b41bf032dbbfe15788728/mlx/backend/metal/allocator.cpp). Materialize MLX producers → `mlx::core::synchronize(stream)` → Metal scatter/read → command-buffer completion with successful status → MLX consumer materialization and synchronization. Hold the associated Metal buffer, MLX wrapper and backing owner through the last consumer. Exercise the write/visibility test with changing sentinels so cached results cannot satisfy it. Keep opaque wrapper storage and application memory leased until both API domains have drained. Record unavailable methods as `NOT_RUN` and observed API/ordering failures as `FAIL` with raw results. If A qualifies through Task 4, record unattempted B as `NOT_RUN` with the reason that A satisfied the decision criteria.
- [ ] Run `ctest --preset macos-arm64-debug --no-tests=error --output-on-failure -R '^T-M0-05[.]'` and inspect individual pass, fail and skip results. Save ordered events and the release/reuse evidence. Checkpoint available adapters and precise blockers.

## Task 4 · Measure copies and allocations in the fixed-append interval

**Files** `spikes/paged_kv/{arena.hpp,arena.cpp,mlx_extension.cpp,metal_bridge.cpp}`, `tests/integration/paged_spike.cpp`, `artifacts/M0/M0.05/`.

**Interfaces** Each `scale` record identifies route, capacity, arena ID, iteration, allocated bytes by purpose, dedicated copy and host-transfer bytes, scatter bytes, ordered completion and trace interval ID. Record evidence for one warm capture per capacity on every route still eligible for A/B. Use separate correctness snapshots outside that interval.

- [ ] Add traffic controls that deliberately gather a dense history or clone the entire guarded arena inside the measured interval. Require the accounting to identify the gather and the exact clone size for that capacity. Add a host KV transfer control and assert a nonzero host-transfer counter. Establish the controls before recording positive evidence.
- [ ] Preallocate each arena under a 32 MiB tracked probe-allocation cap, warm compilation and resident resources with 3 runs, then record 10 independently completed append/read iterations per capacity. Restore the original slot on-device and fence it outside the interval between repetitions. Reset relevant MLX peak counters after warmup and capture native Metal allocations/blits independently. Classify persistent reservation, bridge, scatter, direct attention loads, metadata, scratch, readback and any allocator-cache deltas. Report process footprint independently from allocator totals.
- [ ] Configure and build `macos-arm64-release`. For each route still eligible, run the following command with a fresh absolute trace destination. `scale` emits samples for all three capacities and uses a separate capture interval for each capacity in the trace. On B with separate queues use device capture after verifying it includes the MLX and Metal commands, or capture and correlate each queue with the same handoff IDs. [M0.02 trace convention](../../../artifacts/M0/M0.02/trace-reference.json) · [Metal capture API](https://developer.apple.com/documentation/metal/mtlcapturemanager).

  ```sh
  mkdir -p build/macos-arm64-release/m0.05
  MTL_CAPTURE_ENABLED=1 ./build/macos-arm64-release/edgellm-paged-kv-probe \
    --route A --case scale \
    --kernel-dir build/macos-arm64-release/paged-kv-kernels \
    --out build/macos-arm64-release/m0.05/A \
    --trace "$PWD/build/macos-arm64-release/m0.05/route-a.gputrace"
  ```

- [ ] Reconcile observed commands, transfers, allocation identities and bytes with the fixture and traffic limits above. Retain sample rows, trace interval, digest, size, capture command and attribution for each relevant allocation and copy. Require trace inspection or equivalent attributed device evidence. A trace bundle without readable attribution leaves that check `NOT_RUN`. A measured bounce, dense gather or arena-sized copy is `FAIL`. Keep bulky captures under the ignored build tree and commit their references. Checkpoint the traffic evidence.

## Task 5 · Select the route, validate the matrix and publish ADR 0003

**Files** `tools/gates/m0_05.py`, `tests/integration/paged_gate_contract.py`, `CMakeLists.txt`, `docs/adr/0003-physical-kv.md`, `docs/implementation/detailed/M0-feasibility.md`, `artifacts/M0/M0.05/`.

**Interfaces** Implement `select_route(rows: list[dict]) -> str` and `validate_closeout(package: Path) -> None` in the offline validator, with CLI `python3 tools/gates/m0_05.py --package artifacts/M0/M0.05`. Rows carry `id`, `route`, `target`, `required_for`, `status`, `evidence` and `reason`. Each route uses check IDs `api-and-ownership`, `direct-parity`, `write-isolation`, `fence-and-reuse`, `bounded-traffic` and `trace-attribution`. Put the selected route and separate `decision` status in `gate.json`. The candidate matrix contains `paging_route`, `selected_cache`, `hardware_paging_enabled`, `m4_physical_eligible` and `mock_paging_allowed`.

- [ ] Register `T-M0-05.contract` following the existing standard-library Python CTest pattern. Assert A wins when both complete on the nominated target, B wins when A lacks a required pass and B has all six, and C wins when neither qualifies. Mutate fixtures to remove one capacity, swap route or target, remove a source/lock/capture reference, pair C with an enabled hardware flag, or turn an unavailable run into a `PASS` row. Every mutation must be rejected. Assert `select_route` ignores a standalone Metal-control result. Run the filtered contract to observe red before adding the validator.
- [ ] Implement the route selection and validate the artifacts together. Require one passing device-backed row per required check ID on the same nominated target, source, pins and fixture for A/B. Reject duplicate or conflicting rows and validate referenced evidence against the recorded run identity and digests. Require B evidence for the actual bidirectional MLX/Metal handoff, and verify exact capacity coverage and attributed traffic for either route. Use `FAIL` for an observed assertion failure and `NOT_RUN` for a never-run or unevidenced check, with a reason in either case. Use `N/A` only for excluded optional scope with a reason. `decision=PASS` means the recorded route follows from the evidence, including a justified C. Individual device gate statuses remain as measured.
- [ ] Publish ADR 0003 with the selected route, the tested envelope, ownership and synchronization primitives, unresolved findings, copy/trace receipts and the M4 handoff. For all routes, `selected_cache=dense` and `hardware_paging_enabled=false` at this milestone. Set `m4_physical_eligible=true` only on A/B. For C, explicitly mark hardware paging unsupported, keep mock paging allowed, and record what evidence would justify revisiting the decision. Update the M0.05 work-package steps with actual results and relative links. Treat the package matrix as input to the later M0.06 gate and M7 support matrix.
- [ ] Archive `README.md`, `environment.json`, `red-evidence.md`, `sentinels.json`, `ordering.jsonl`, `capacity-sweep.jsonl`, `trace-reference.json`, `gate.json` and `capability-matrix.json` under `artifacts/M0/M0.05/`. For unavailable measurements retain a status row and reason with no synthetic device samples. Record exact commands, revision, dependency and fixture digests, target configuration, timestamps, exit codes, expected/observed results and hashes or locations of the raw records. Record unavailable tools, including `xctrace` if CLT-only, separately from the attribution finding.
- [ ] Run the verification matrix below. Checkpoint ADR, candidate matrix and evidence together.

## Verification and completion

| Check | Command and expected result |
|---|---|
| Named package and predecessor | After `cmake --preset macos-arm64-debug` and `cmake --build --preset macos-arm64-debug`, run `ctest --preset macos-arm64-debug --no-tests=error --output-on-failure -R '^T-M0-0(2\|5)[.]'`. Portable fixture and decision assertions pass. Any native failure or skip is identified by case and reconciled with its gate row. |
| MLX-off portability | `cmake --preset macos-arm64-debug -B build/m0-05-core -DEDGELLM_MLX=OFF -DEDGELLM_BUNDLE_MLX=OFF` then `cmake --build build/m0-05-core` and `ctest --test-dir build/m0-05-core --no-tests=error --output-on-failure`. Inspect `ctest --test-dir build/m0-05-core -N` for the portable M0.05 cases and absence of GPU entries. On native ARM64 Linux run `ci/test-preset.sh linux-arm64-debug -R '^T-M0-05[.](fixture\|contract)$'` explicitly, since the existing CI workflow uses package-specific filters. |
| Route audit | `python3 tools/gates/m0_05.py --package artifacts/M0/M0.05` exits 0 on the archived evidence. The ADR, gate and candidate matrix agree. A/B have attributed successful device traces and bounded copies, or C retains the exact failed or unavailable evidence and selects dense. |
| Scope and evidence | `git diff --check` passes. The change contains spike code, tests, decision and compact evidence. Every issue checkbox maps to the acceptance table below. |

| Issue #9 acceptance | Evidence to inspect |
|---|---|
| Direct reads agree with a dense oracle. A[32] changes only its private slot. | `T-M0-05.fixture`, target-device cases and `sentinels.json` |
| Write/read/fence ordering, storage lifetime and reuse are captured. | `ordering.jsonl`, native lifetime checks and ADR ownership/teardown notes |
| A/B append avoids host KV bounce and arena-sized copying as capacity grows. | `capacity-sweep.jsonl`, traffic controls and `trace-reference.json` |
| C preserves failed/unavailable device evidence and disables hardware paging. | `gate.json`, `capability-matrix.json` and ADR 0003 |
| Reproducible evidence starts with the named failing test or fixture. | `red-evidence.md`, `environment.json` and the package evidence index |
